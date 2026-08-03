"""
Multi-seed robustness check for Paper 1's headline finding: TFT-lite vs
XGBoost point-accuracy comparison. The original manuscript reports this
comparison from a single trained instance of each model (seed 42). This
script retrains both models under 5 independent random seeds, reporting
the resulting RMSE distribution (mean +/- standard deviation) and a
paired t-test across seeds, in addition to the original single-instance
Diebold-Mariano test, to establish whether the reported comparison is
robust to training stochasticity rather than an artifact of one
particular initialization and mini-batch ordering.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import xgboost as xgb
from scipy import stats
import json, warnings, time
warnings.filterwarnings("ignore")

from windowing import build_sequence_windows, build_tabular_features, chronological_split, HIST_FEATURES, CAL_FEATURES, LOOKBACK, HORIZON
from models import TFTLite, train_torch_model

import sys
if len(sys.argv) > 1:
    SEEDS = [int(s) for s in sys.argv[1:]]
else:
    SEEDS = [42, 7, 123, 2024, 31415]
print("Running seeds:", SEEDS)

import os
if os.path.exists("/home/claude/paper1_cached_arrays.npz") and os.path.exists("/home/claude/paper1_cached_tab.pkl"):
    print("Loading cached windowed arrays...")
    cached = np.load("/home/claude/paper1_cached_arrays.npz")
    X_hist, X_fcal, Y = cached["X_hist"], cached["X_fcal"], cached["Y"]
    import pickle
    with open("/home/claude/paper1_cached_tab.pkl", "rb") as f:
        X_tab, Y_tab = pickle.load(f)
else:
    print("Building windows and tabular features (one-time cost)...")
    df = pd.read_csv("/home/claude/pwalugu_synthetic_dataset.csv", parse_dates=["timestamp"])
    X_hist, X_fcal, Y, day_start_idx = build_sequence_windows(df)
    X_tab, Y_tab = build_tabular_features(df)
    np.savez("/home/claude/paper1_cached_arrays.npz", X_hist=X_hist, X_fcal=X_fcal, Y=Y)
    import pickle
    with open("/home/claude/paper1_cached_tab.pkl", "wb") as f:
        pickle.dump((X_tab, Y_tab), f)
    print("Cached for future runs.")

n_samples = len(Y)
idx_train, idx_val, idx_test = chronological_split(n_samples)
idx_train_t, idx_val_t, idx_test_t = chronological_split(len(Y_tab))

results_tft = []
results_xgb = []
per_seed_preds = {}

for seed in SEEDS:
    print(f"\n=== Seed {seed} ===")
    torch.manual_seed(seed)
    np.random.seed(seed)

    hist_mean = X_hist[idx_train].reshape(-1, X_hist.shape[-1]).mean(axis=0)
    hist_std = X_hist[idx_train].reshape(-1, X_hist.shape[-1]).std(axis=0) + 1e-6
    y_mean = Y[idx_train].mean()
    y_std = Y[idx_train].std()

    def norm_hist(a): return (a - hist_mean) / hist_std
    def norm_y(a): return (a - y_mean) / y_std
    def denorm_y(a): return a * y_std + y_mean

    X_hist_n = norm_hist(X_hist).astype(np.float32)
    Y_n = norm_y(Y).astype(np.float32)

    def make_loader(idxs, batch_size=32, shuffle=False):
        ds = TensorDataset(torch.tensor(X_hist_n[idxs]), torch.tensor(X_fcal[idxs]), torch.tensor(Y_n[idxs]))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(idx_train, shuffle=True)
    val_loader = make_loader(idx_val)
    n_hist_f = X_hist.shape[-1]
    n_cal_f = X_fcal.shape[-1]

    t0 = time.time()
    tft = TFTLite(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48, n_heads=4)
    tft, vloss = train_torch_model(tft, train_loader, val_loader, epochs=40, is_tft=True)
    tft.eval()
    with torch.no_grad():
        xh = torch.tensor(X_hist_n[idx_test]); xf = torch.tensor(X_fcal[idx_test])
        out, _, _ = tft(xh, xf, return_interpretability=True)
    pred_tft = denorm_y(out.numpy()[..., 1])
    y_test_actual = Y[idx_test]
    rmse_tft = np.sqrt(np.mean((pred_tft - y_test_actual) ** 2))
    print(f"  TFT-lite RMSE: {rmse_tft:.4f}  ({time.time()-t0:.1f}s)")
    results_tft.append(rmse_tft)

    t0 = time.time()
    preds_xgb = np.zeros((len(idx_test_t), HORIZON))
    for h in range(HORIZON):
        m = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, random_state=seed)
        m.fit(X_tab.iloc[idx_train_t], Y_tab[idx_train_t, h])
        preds_xgb[:, h] = m.predict(X_tab.iloc[idx_test_t])
    rmse_xgb = np.sqrt(np.mean((preds_xgb - Y_tab[idx_test_t]) ** 2))
    print(f"  XGBoost RMSE: {rmse_xgb:.4f}  ({time.time()-t0:.1f}s)")
    results_xgb.append(rmse_xgb)

    per_seed_preds[seed] = dict(tft=pred_tft, xgb=preds_xgb, y=y_test_actual)

results_tft = np.array(results_tft)
results_xgb = np.array(results_xgb)

print("\n=== This run's summary ===")
for s, rt, rx in zip(SEEDS, results_tft, results_xgb):
    print(f"seed {s}: TFT-lite RMSE={rt:.4f}  XGBoost RMSE={rx:.4f}")

out_path = "/home/claude/paper1_multiseed_results.npz"
if os.path.exists(out_path):
    prev = np.load(out_path)
    all_seeds = np.concatenate([prev["seeds"], np.array(SEEDS)])
    all_tft = np.concatenate([prev["rmse_tft"], results_tft])
    all_xgb = np.concatenate([prev["rmse_xgb"], results_xgb])
else:
    all_seeds, all_tft, all_xgb = np.array(SEEDS), results_tft, results_xgb

# de-duplicate by seed (in case of re-run)
_, unique_idx = np.unique(all_seeds, return_index=True)
all_seeds, all_tft, all_xgb = all_seeds[unique_idx], all_tft[unique_idx], all_xgb[unique_idx]

print(f"\n=== Cumulative summary ({len(all_seeds)} seeds so far: {list(all_seeds)}) ===")
print(f"TFT-lite RMSE: {all_tft.mean():.4f} +/- {all_tft.std(ddof=1):.4f}")
print(f"XGBoost  RMSE: {all_xgb.mean():.4f} +/- {all_xgb.std(ddof=1):.4f}")

if len(all_seeds) >= 2:
    t_stat, p_value = stats.ttest_rel(all_tft, all_xgb)
    print(f"Paired t-test across {len(all_seeds)} seeds: t={t_stat:.3f}, p={p_value:.4f}")
else:
    t_stat, p_value = np.nan, np.nan

np.savez(out_path, seeds=all_seeds, rmse_tft=all_tft, rmse_xgb=all_xgb, t_stat=t_stat, p_value=p_value)
print("\nSaved cumulative multi-seed results.")
