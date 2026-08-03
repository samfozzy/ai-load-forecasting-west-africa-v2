import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
import json

from windowing import build_tabular_features, chronological_split, HIST_FEATURES

art = np.load("/home/claude/experiment_artifacts.npz")
y_test = art["y_test"]; tft_preds = art["tft_preds"]; xgb_preds = art["xgb_preds"]
persistence_preds = art["persistence_preds"]; lstm_preds = art["lstm_preds"]
var_w = art["tft_var_weights"]     # (n_test, 168, 7)
attn_w = art["tft_attn_weights"]   # (n_test, 24, 192)

plt.rcParams.update({"font.size": 10, "figure.dpi": 140})

# ---- Fig 1: forecast vs actual, two representative test days ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, day_idx, title in zip(axes, [20, 90], ["Test day 20 (dry-season-like)", "Test day 90 (rainy-season-like)"]):
    ax.plot(y_test[day_idx], "k-", lw=2, label="Actual net load")
    ax.plot(tft_preds[day_idx], "C0--", lw=1.8, label="TFT-lite (proposed)")
    ax.plot(xgb_preds[day_idx], "C1:", lw=1.5, label="XGBoost")
    ax.plot(persistence_preds[day_idx], "C2:", lw=1.2, alpha=0.7, label="Persistence")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Net load (MW)")
    ax.set_title(title)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("/home/claude/fig1_forecast_vs_actual.png")
plt.close(fig)

# ---- Fig 2: TFT-lite variable selection weights (native interpretability) ----
mean_weights = var_w.mean(axis=(0, 1))  # (7,)
fig, ax = plt.subplots(figsize=(6, 4))
order = np.argsort(mean_weights)[::-1]
ax.barh([HIST_FEATURES[i] for i in order][::-1], mean_weights[order][::-1], color="C0")
ax.set_xlabel("Mean variable-selection weight")
ax.set_title("TFT-lite: global feature importance\n(native Variable Selection Network output)")
fig.tight_layout()
fig.savefig("/home/claude/fig2_variable_selection_weights.png")
plt.close(fig)

# time-of-day conditional weights for the two most important dynamic features
fig, ax = plt.subplots(figsize=(7, 4))
hours_in_window = np.arange(168) % 24
for feat_name in ["net_load_mw", "ghi_wm2", "bess_soc_mwh"]:
    fi = HIST_FEATURES.index(feat_name)
    w_by_hour = [var_w[:, hours_in_window == h, fi].mean() for h in range(24)]
    ax.plot(range(24), w_by_hour, marker="o", ms=3, label=feat_name)
ax.set_xlabel("Hour of day (within lookback window)")
ax.set_ylabel("Mean selection weight")
ax.set_title("How feature importance shifts across the day")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("/home/claude/fig3_weights_by_hour.png")
plt.close(fig)

# ---- Fig 4: Attention heatmap (which lagged hours matter for each forecast hour) ----
mean_attn = attn_w.mean(axis=0)  # (24 future steps, 192 = 168 hist + 24 future)
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(mean_attn, aspect="auto", cmap="viridis",
               extent=[-168, 24, 24, 0])
ax.set_xlabel("Relative hour (negative = history, positive = within forecast horizon)")
ax.set_ylabel("Forecast horizon hour (0 = next hour after cutoff)")
ax.set_title("TFT-lite mean self-attention map (test set)")
fig.colorbar(im, ax=ax, label="Attention weight")
fig.tight_layout()
fig.savefig("/home/claude/fig4_attention_heatmap.png")
plt.close(fig)

# ---- Fig 5: SHAP on XGBoost for two representative horizons (midday vs evening peak) ----
print("Rebuilding tabular data + XGBoost models for SHAP (h=12 midday, h=19 evening peak)...")
df = pd.read_csv("/home/claude/pwalugu_synthetic_dataset.csv", parse_dates=["timestamp"])
X_tab, Y_tab = build_tabular_features(df)
idx_train_t, idx_val_t, idx_test_t = chronological_split(len(Y_tab))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, h, label in zip(axes, [12, 19], ["Horizon h=12 (midday, solar-driven)", "Horizon h=19 (evening peak, demand-driven)"]):
    m = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, random_state=42)
    m.fit(X_tab.iloc[idx_train_t], Y_tab[idx_train_t, h])
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(X_tab.iloc[idx_test_t])
    mean_abs_shap = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:8]
    ax.barh([X_tab.columns[i] for i in top_idx][::-1], mean_abs_shap[top_idx][::-1], color="C3")
    ax.set_xlabel("Mean |SHAP value| (MW)")
    ax.set_title(label)
fig.suptitle("XGBoost SHAP feature importance shifts with time of day")
fig.tight_layout()
fig.savefig("/home/claude/fig5_shap_comparison.png")
plt.close(fig)

print("All figures saved.")
