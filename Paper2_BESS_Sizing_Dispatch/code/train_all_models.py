"""
Paper 2, Part 0: Multi-model probabilistic (quantile) forecasting comparison.

Trains and evaluates FOUR quantile-forecasting models on the identical
recalibrated Pwalugu dataset and train/val/test split used throughout this
pipeline:
  1. TFT-lite       (Paper 1's proposed architecture, reused unmodified)
  2. LSTM-Quantile   (Paper 1's LSTM backbone + quantile heads/loss)
  3. CNN-GRU hybrid  (new: 1D convolution + GRU encoder-decoder)
  4. XGBoost-Quantile (gradient-boosted trees, native quantile objective)

For each model, this script computes probabilistic forecast quality metrics
(pinball loss, empirical coverage, sharpness, Winkler/interval score) and
saves each model's quantile forecasts for the downstream sizing and
dispatch analyses (Parts A and B) to use.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import xgboost as xgb
import json, warnings
warnings.filterwarnings("ignore")

from windowing import build_sequence_windows, build_tabular_features, chronological_split, HIST_FEATURES, CAL_FEATURES, LOOKBACK, HORIZON
from models import TFTLite, train_torch_model
from models2 import LSTMQuantile, CNNGRUQuantile, train_quantile_torch_model

RNG_SEED = 42
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)
QUANTILES = (0.1, 0.5, 0.9)

print("Loading recalibrated Pwalugu dataset...")
df = pd.read_csv("pwalugu_synthetic_dataset.csv", parse_dates=["timestamp"])

X_hist, X_fcal, Y, day_start_idx = build_sequence_windows(df)
n_samples = len(Y)
idx_train, idx_val, idx_test = chronological_split(n_samples)
print(f"Samples: total={n_samples}, train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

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
y_test_actual = Y[idx_test]

results = {}
forecasts = {}

# ---------------- 1. TFT-lite ----------------
print("\n[1/4] Training TFT-lite...")
tft = TFTLite(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48, n_heads=4)
tft, vloss = train_torch_model(tft, train_loader, val_loader, epochs=40, is_tft=True, quantiles=QUANTILES)
tft.eval()
with torch.no_grad():
    xh = torch.tensor(X_hist_n[idx_test]); xf = torch.tensor(X_fcal[idx_test])
    out, _, _ = tft(xh, xf, return_interpretability=True)
out_np = denorm_y(out.numpy())
forecasts["TFT-lite"] = out_np
print(f"  val quantile loss: {vloss:.4f}")

# ---------------- 2. LSTM-Quantile ----------------
print("\n[2/4] Training LSTM-Quantile...")
lstmq = LSTMQuantile(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48, quantiles=QUANTILES)
lstmq, vloss = train_quantile_torch_model(lstmq, train_loader, val_loader, epochs=40, quantiles=QUANTILES)
lstmq.eval()
with torch.no_grad():
    out = lstmq(xh, xf)
out_np = denorm_y(out.numpy())
forecasts["LSTM-Quantile"] = out_np
print(f"  val quantile loss: {vloss:.4f}")

# ---------------- 3. CNN-GRU hybrid ----------------
print("\n[3/4] Training CNN-GRU hybrid quantile model...")
cnngru = CNNGRUQuantile(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48, conv_channels=32, quantiles=QUANTILES)
cnngru, vloss = train_quantile_torch_model(cnngru, train_loader, val_loader, epochs=40, quantiles=QUANTILES)
cnngru.eval()
with torch.no_grad():
    out = cnngru(xh, xf)
out_np = denorm_y(out.numpy())
forecasts["CNN-GRU-Quantile"] = out_np
print(f"  val quantile loss: {vloss:.4f}")

# ---------------- 4. XGBoost-Quantile ----------------
print("\n[4/4] Training XGBoost-Quantile (24 horizons x 3 quantiles = 72 models)...")
X_tab, Y_tab = build_tabular_features(df)
idx_train_t, idx_val_t, idx_test_t = chronological_split(len(Y_tab))
assert len(Y_tab) == n_samples

xgb_out = np.zeros((len(idx_test_t), HORIZON, len(QUANTILES)))
for qi, q in enumerate(QUANTILES):
    for h in range(HORIZON):
        m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                              n_estimators=200, max_depth=4, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, random_state=RNG_SEED)
        m.fit(X_tab.iloc[idx_train_t], Y_tab[idx_train_t, h])
        xgb_out[:, h, qi] = m.predict(X_tab.iloc[idx_test_t])
forecasts["XGBoost-Quantile"] = xgb_out
print("  done.")

# ---------------- Sort quantiles (avoid crossing) and evaluate ----------------
def pinball_loss(y_true, y_pred_q, q):
    err = y_true - y_pred_q
    return np.mean(np.maximum(q * err, (q - 1) * err))

def winkler_score(y_true, lo, hi, alpha=0.2):
    width = hi - lo
    below = (y_true < lo)
    above = (y_true > hi)
    score = width.copy()
    score = np.where(below, width + (2/alpha) * (lo - y_true), score)
    score = np.where(above, width + (2/alpha) * (y_true - hi), score)
    return score.mean()

summary_rows = []
for name, out_np in forecasts.items():
    stacked = np.sort(out_np, axis=-1)
    p10, p50, p90 = stacked[..., 0], stacked[..., 1], stacked[..., 2]
    forecasts[name] = np.stack([p10, p50, p90], axis=-1)

    pb10 = pinball_loss(y_test_actual, p10, 0.1)
    pb50 = pinball_loss(y_test_actual, p50, 0.5)
    pb90 = pinball_loss(y_test_actual, p90, 0.9)
    avg_pinball = (pb10 + pb50 + pb90) / 3

    cov_80 = np.mean((y_test_actual >= p10) & (y_test_actual <= p90)) * 100
    cov_50 = np.mean(y_test_actual <= p50) * 100
    sharpness = np.mean(p90 - p10)
    winkler = winkler_score(y_test_actual, p10, p90, alpha=0.2)
    rmse_median = np.sqrt(np.mean((y_test_actual - p50) ** 2))
    mae_median = np.mean(np.abs(y_test_actual - p50))

    summary_rows.append(dict(model=name, pinball_p10=pb10, pinball_p50=pb50, pinball_p90=pb90,
                              avg_pinball=avg_pinball, coverage_80=cov_80, coverage_50=cov_50,
                              sharpness=sharpness, winkler_score=winkler,
                              rmse_median=rmse_median, mae_median=mae_median))

summary_df = pd.DataFrame(summary_rows).set_index("model")
print("\n=== PROBABILISTIC FORECAST COMPARISON (test set, n=%d days) ===" % len(y_test_actual))
print(summary_df.round(3))
summary_df.to_csv("paper2_model_comparison.csv")

np.savez("paper2_all_model_forecasts.npz",
         y_test=y_test_actual,
         **{f"{name}": arr for name, arr in forecasts.items()})

print("\nSaved model comparison table and all model forecasts.")
