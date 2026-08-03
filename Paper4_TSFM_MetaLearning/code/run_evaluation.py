"""
Evaluates all model/training-strategy combinations on the Ghana target
domain's held-out test set, sweeping few-shot training data budgets to
test how the ranking among strategies changes as more target data becomes
available -- this paper's central data-scarcity experiment.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import time, copy

from windowing4 import build_target_dataset, HIST_FEATURES
from models4 import PatchTransformer, seasonal_naive_forecast, train_model

SEED = 5
torch.manual_seed(SEED)
np.random.seed(SEED)

print("Loading Ghana target domain...")
target = pd.read_csv("ghana_target.csv", parse_dates=["timestamp"])
GHANA_PEAK_MW = 3952.0
Xh, Xf, Y = build_target_dataset(target, peak_mw=GHANA_PEAK_MW)
n = len(Y)
print("Ghana samples:", n)

N_TEST = 200
idx_test = np.arange(n - N_TEST, n)
idx_available = np.arange(0, n - N_TEST)
print(f"Test set: {N_TEST} days (fixed). Available pool for few-shot budgets: {len(idx_available)} days.")

Xh_t = torch.tensor(Xh, dtype=torch.float32)
Xf_t = torch.tensor(Xf, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)

test_loader = DataLoader(TensorDataset(Xh_t[idx_test], Xf_t[idx_test], Y_t[idx_test]), batch_size=64)


def evaluate(model):
    model.eval()
    preds = []
    with torch.no_grad():
        for xh, xf, y in test_loader:
            preds.append(model(xh, xf).numpy())
    return np.concatenate(preds, axis=0)


def metrics_mw(pred_norm, y_norm, peak_mw):
    pred = pred_norm * peak_mw
    y = y_norm * peak_mw
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    mae = np.mean(np.abs(pred - y))
    mape = np.mean(np.abs(pred - y) / np.maximum(np.abs(y), 0.02 * peak_mw)) * 100
    return rmse, mae, mape


results = []
y_test_norm = Y[idx_test]

print("\nEvaluating seasonal naive baseline...")
naive_pred = seasonal_naive_forecast(torch.tensor(Xh[idx_test][:, :, 0], dtype=torch.float32)).numpy()
rmse, mae, mape = metrics_mw(naive_pred, y_test_norm, GHANA_PEAK_MW)
results.append(dict(strategy="Seasonal-naive", budget_days=0, RMSE=rmse, MAE=mae, MAPE=mape))
print(f"  Seasonal-naive: RMSE={rmse:.1f} MAE={mae:.1f} MAPE={mape:.2f}%")

print("\nEvaluating zero-shot (no target adaptation)...")
tsfm_zero = PatchTransformer()
tsfm_zero.load_state_dict(torch.load("tsfm_pretrained.pt"))
pred = evaluate(tsfm_zero)
rmse, mae, mape = metrics_mw(pred, y_test_norm, GHANA_PEAK_MW)
results.append(dict(strategy="TSFM-zeroshot", budget_days=0, RMSE=rmse, MAE=mae, MAPE=mape))
print(f"  TSFM-zeroshot: RMSE={rmse:.1f} MAE={mae:.1f} MAPE={mape:.2f}%")

reptile_zero = PatchTransformer()
reptile_zero.load_state_dict(torch.load("reptile_pretrained.pt"))
pred = evaluate(reptile_zero)
rmse, mae, mape = metrics_mw(pred, y_test_norm, GHANA_PEAK_MW)
results.append(dict(strategy="Reptile-zeroshot", budget_days=0, RMSE=rmse, MAE=mae, MAPE=mape))
print(f"  Reptile-zeroshot: RMSE={rmse:.1f} MAE={mae:.1f} MAPE={mape:.2f}%")

BUDGETS = [14, 30, 60, 90, len(idx_available)]
all_preds_by_budget = {}

for budget in BUDGETS:
    print(f"\n=== Few-shot budget: {budget} days ===")
    idx_fewshot = idx_available[-budget:] if budget < len(idx_available) else idx_available
    n_fs = len(idx_fewshot)
    n_fs_val = max(int(n_fs * 0.15), 3)
    fs_train_loader = DataLoader(TensorDataset(Xh_t[idx_fewshot[:-n_fs_val]], Xf_t[idx_fewshot[:-n_fs_val]],
                                                 Y_t[idx_fewshot[:-n_fs_val]]), batch_size=min(16, n_fs), shuffle=True)
    fs_val_loader = DataLoader(TensorDataset(Xh_t[idx_fewshot[-n_fs_val:]], Xf_t[idx_fewshot[-n_fs_val:]],
                                               Y_t[idx_fewshot[-n_fs_val:]]), batch_size=min(16, n_fs_val))

    tsfm_ft = PatchTransformer()
    tsfm_ft.load_state_dict(torch.load("tsfm_pretrained.pt"))
    tsfm_ft, _ = train_model(tsfm_ft, fs_train_loader, fs_val_loader, epochs=20, patience=4, lr=5e-4)
    pred = evaluate(tsfm_ft)
    rmse, mae, mape = metrics_mw(pred, y_test_norm, GHANA_PEAK_MW)
    results.append(dict(strategy="TSFM-finetuned", budget_days=budget, RMSE=rmse, MAE=mae, MAPE=mape))
    print(f"  TSFM-finetuned: RMSE={rmse:.1f} MAE={mae:.1f} MAPE={mape:.2f}%")
    all_preds_by_budget[("TSFM-finetuned", budget)] = pred

    reptile_ad = PatchTransformer()
    reptile_ad.load_state_dict(torch.load("reptile_pretrained.pt"))
    reptile_ad, _ = train_model(reptile_ad, fs_train_loader, fs_val_loader, epochs=20, patience=4, lr=5e-4)
    pred = evaluate(reptile_ad)
    rmse, mae, mape = metrics_mw(pred, y_test_norm, GHANA_PEAK_MW)
    results.append(dict(strategy="Reptile-adapted", budget_days=budget, RMSE=rmse, MAE=mae, MAPE=mape))
    print(f"  Reptile-adapted: RMSE={rmse:.1f} MAE={mae:.1f} MAPE={mape:.2f}%")
    all_preds_by_budget[("Reptile-adapted", budget)] = pred

    scratch = PatchTransformer()
    scratch, _ = train_model(scratch, fs_train_loader, fs_val_loader, epochs=20, patience=4, lr=1e-3)
    pred = evaluate(scratch)
    rmse, mae, mape = metrics_mw(pred, y_test_norm, GHANA_PEAK_MW)
    results.append(dict(strategy="FromScratch", budget_days=budget, RMSE=rmse, MAE=mae, MAPE=mape))
    print(f"  FromScratch: RMSE={rmse:.1f} MAE={mae:.1f} MAPE={mape:.2f}%")
    all_preds_by_budget[("FromScratch", budget)] = pred

results_df = pd.DataFrame(results)
results_df.to_csv("paper4_results_table.csv", index=False)
print("\nSaved results table.")
print(results_df.to_string(index=False))

np.savez("paper4_test_predictions.npz", y_test=y_test_norm, peak_mw=GHANA_PEAK_MW,
         **{f"{k[0]}__{k[1]}": v for k, v in all_preds_by_budget.items()})
print("\nSaved test predictions.")
