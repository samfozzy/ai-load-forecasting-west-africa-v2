import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import xgboost as xgb
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import json, warnings
warnings.filterwarnings("ignore")

from windowing import build_sequence_windows, build_tabular_features, chronological_split, HIST_FEATURES, CAL_FEATURES, LOOKBACK, HORIZON
from models import TFTLite, LSTMBaseline, train_torch_model, quantile_loss

RNG_SEED = 42
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

print("Loading dataset...")
df = pd.read_csv("/home/claude/pwalugu_synthetic_dataset.csv", parse_dates=["timestamp"])

print("Building sequence windows (LSTM / TFT-lite)...")
X_hist, X_fcal, Y, day_start_idx = build_sequence_windows(df)
n_samples = len(Y)
idx_train, idx_val, idx_test = chronological_split(n_samples)
print(f"Samples: total={n_samples}, train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

# --- standardize historical numeric features + target using TRAIN stats only ---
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
    ds = TensorDataset(
        torch.tensor(X_hist_n[idxs]), torch.tensor(X_fcal[idxs]), torch.tensor(Y_n[idxs])
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(idx_train, shuffle=True)
val_loader = make_loader(idx_val)
test_loader = make_loader(idx_test)

n_hist_f = X_hist.shape[-1]
n_cal_f = X_fcal.shape[-1]

# ---------------- Train LSTM baseline ----------------
print("Training LSTM baseline...")
lstm = LSTMBaseline(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48)
lstm, lstm_val = train_torch_model(lstm, train_loader, val_loader, epochs=40, is_tft=False)
print(f"  LSTM best val MSE (normalized): {lstm_val:.4f}")

# ---------------- Train TFT-lite (proposed) ----------------
print("Training TFT-lite...")
tft = TFTLite(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48, n_heads=4)
tft, tft_val = train_torch_model(tft, train_loader, val_loader, epochs=40, is_tft=True)
print(f"  TFT-lite best val quantile loss (normalized): {tft_val:.4f}")

# ---------------- Predict on test set (torch models) ----------------
def predict_torch(model, is_tft=False):
    model.eval()
    preds = []
    with torch.no_grad():
        xh = torch.tensor(X_hist_n[idx_test])
        xf = torch.tensor(X_fcal[idx_test])
        if is_tft:
            out, var_w, attn_w = model(xh, xf, return_interpretability=True)
            median = out[..., 1].numpy()  # p50 quantile
            preds = denorm_y(median)
            return preds, out.numpy(), var_w.numpy(), attn_w.numpy()
        else:
            out = model(xh, xf).numpy()
            preds = denorm_y(out)
            return preds, None, None, None

lstm_preds, _, _, _ = predict_torch(lstm, is_tft=False)
tft_preds, tft_full, tft_var_weights, tft_attn_weights = predict_torch(tft, is_tft=True)

# ---------------- XGBoost (tabular, one model per horizon hour) ----------------
print("Building tabular features + training XGBoost (24 horizon models)...")
X_tab, Y_tab = build_tabular_features(df)
n_tab = len(Y_tab)
idx_train_t, idx_val_t, idx_test_t = chronological_split(n_tab)
assert n_tab == n_samples, f"tabular/sequence sample count mismatch: {n_tab} vs {n_samples}"

xgb_models = []
xgb_preds = np.zeros((len(idx_test_t), HORIZON))
for h in range(HORIZON):
    m = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, random_state=RNG_SEED)
    m.fit(X_tab.iloc[idx_train_t], Y_tab[idx_train_t, h])
    xgb_models.append(m)
    xgb_preds[:, h] = m.predict(X_tab.iloc[idx_test_t])
print("  XGBoost trained.")

# ---------------- Persistence baseline (yesterday's profile repeats) ----------------
persistence_preds = X_tab.iloc[idx_test_t][[f"yday_h{h}" for h in range(HORIZON)]].values

# ---------------- Holt-Winters (walk-forward, refit every 7 days) ----------------
print("Running Holt-Winters walk-forward (refit weekly)...")
net_load_series = df["net_load_mw"].values
test_start_hour = day_start_idx[idx_test[0]]
hw_preds = np.zeros((len(idx_test), HORIZON))
refit_every_days = 7
i = 0
while i < len(idx_test):
    fit_end_hour = day_start_idx[idx_test[i]]  # data available up to (exclusive) this hour
    train_series = net_load_series[:fit_end_hour]
    try:
        hw_model = ExponentialSmoothing(
            train_series[-24*150:], trend="add", damped_trend=True, seasonal="add",
            seasonal_periods=24, initialization_method="estimated"
        ).fit(optimized=True)
        chunk_days = min(refit_every_days, len(idx_test) - i)
        fc = hw_model.forecast(chunk_days * HORIZON)
        for d in range(chunk_days):
            hw_preds[i + d] = fc[d*HORIZON:(d+1)*HORIZON]
    except Exception as e:
        # fallback: seasonal-naive if HW fails to converge for a window
        for d in range(min(refit_every_days, len(idx_test) - i)):
            hw_preds[i + d] = persistence_preds[i + d]
    i += refit_every_days
print("  Holt-Winters done.")

# ---------------- Metrics ----------------
y_test = Y[idx_test]  # original MW units, shape (n_test, 24)

def metrics(pred, true):
    err = pred - true
    rmse = np.sqrt(np.mean(err**2))
    mae = np.mean(np.abs(err))
    mape = np.mean(np.abs(err) / np.maximum(np.abs(true), 1e-3)) * 100
    nrmse = rmse / np.mean(np.abs(true)) * 100
    return dict(RMSE=rmse, MAE=mae, MAPE=mape, nRMSE=nrmse)

results = {
    "Persistence (naive)": metrics(persistence_preds, y_test),
    "Holt-Winters (seasonal exp. smoothing)": metrics(hw_preds, y_test),
    "XGBoost": metrics(xgb_preds, y_test),
    "LSTM": metrics(lstm_preds, y_test),
    "TFT-lite (proposed, explainable)": metrics(tft_preds, y_test),
}

res_df = pd.DataFrame(results).T
res_df = res_df[["RMSE", "MAE", "MAPE", "nRMSE"]].round(3)
print("\n=== TEST SET RESULTS (day-ahead, 24h horizon, n_test_days={}) ===".format(len(idx_test)))
print(res_df)
res_df.to_csv("/home/claude/results_table.csv")

# ---------------- Diebold-Mariano test: TFT-lite vs best baseline ----------------
def diebold_mariano(e1, e2, h=24):
    # e1, e2: flattened forecast errors (same length), loss = squared error
    d = e1.flatten()**2 - e2.flatten()**2
    n = len(d)
    dbar = d.mean()
    # Newey-West style variance with lag h-1 for autocorrelation from overlapping horizons
    gamma0 = np.var(d)
    var_d = gamma0
    for lag in range(1, h):
        cov = np.cov(d[:-lag], d[lag:])[0, 1]
        var_d += 2 * (1 - lag / h) * cov
    var_d = max(var_d, 1e-8) / n
    dm_stat = dbar / np.sqrt(var_d)
    from scipy.stats import norm
    p_value = 2 * (1 - norm.cdf(np.abs(dm_stat)))
    return dm_stat, p_value

best_baseline_name = res_df.drop(index="TFT-lite (proposed, explainable)")["RMSE"].idxmin()
baseline_preds_map = {
    "Persistence (naive)": persistence_preds, "Holt-Winters (seasonal exp. smoothing)": hw_preds,
    "XGBoost": xgb_preds, "LSTM": lstm_preds,
}
dm_stat, p_val = diebold_mariano(tft_preds - y_test, baseline_preds_map[best_baseline_name] - y_test)
print(f"\nDiebold-Mariano test, TFT-lite vs best baseline ({best_baseline_name}):")
print(f"  DM statistic = {dm_stat:.3f}, p-value = {p_val:.4f}")

dm_stat_lstm, p_val_lstm = diebold_mariano(tft_preds - y_test, lstm_preds - y_test)
print(f"\nDiebold-Mariano test, TFT-lite vs LSTM:")
print(f"  DM statistic = {dm_stat_lstm:.3f}, p-value = {p_val_lstm:.4f}")

dm_stat_pers, p_val_pers = diebold_mariano(tft_preds - y_test, persistence_preds - y_test)
print(f"\nDiebold-Mariano test, TFT-lite vs Persistence:")
print(f"  DM statistic = {dm_stat_pers:.3f}, p-value = {p_val_pers:.4f}")

# ---------------- Save everything needed for writeup + figures ----------------
np.savez("/home/claude/experiment_artifacts.npz",
         y_test=y_test, tft_preds=tft_preds, lstm_preds=lstm_preds, xgb_preds=xgb_preds,
         persistence_preds=persistence_preds, hw_preds=hw_preds, tft_full=tft_full,
         tft_var_weights=tft_var_weights, tft_attn_weights=tft_attn_weights)

with open("/home/claude/dm_test_result.json", "w") as f:
    json.dump({
        "vs_best_baseline": {"name": best_baseline_name, "dm_stat": float(dm_stat), "p_value": float(p_val)},
        "vs_lstm": {"dm_stat": float(dm_stat_lstm), "p_value": float(p_val_lstm)},
        "vs_persistence": {"dm_stat": float(dm_stat_pers), "p_value": float(p_val_pers)},
    }, f, indent=2)

print("\nSaved: results_table.csv, experiment_artifacts.npz, dm_test_result.json")
