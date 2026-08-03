import sys, os
sys.path.insert(0, "/home/claude/work/scripts")
from style import set_style, PALETTE
set_style()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = "/home/claude/work/processed"
MODELS = "/home/claude/work/models"
FIG = "/home/claude/work/figures"

g = pd.read_csv(f"{DATA}/global_annual.csv")
wf = pd.read_csv(f"{MODELS}/walkforward_predictions.csv")
metrics = pd.read_csv(f"{MODELS}/metrics_table.csv")
future = pd.read_csv(f"{MODELS}/future_forecast_2022_2035.csv")

MODEL_COLORS = {
    "ARIMA": "#1f77b4", "ETS": "#17becf", "RandomForest": "#2ca02c", "XGBoost": "#bcbd22",
    "SVR": "#ff7f0e", "LSTM": "#9467bd", "GRU": "#8c564b",
    "Hybrid_ARIMA_LSTM": "#d62728", "Stacking_Ensemble": "#e377c2",
}
NICE = {"Hybrid_ARIMA_LSTM": "Hybrid ARIMA-LSTM", "Stacking_Ensemble": "Stacking Ensemble",
        "RandomForest": "Random Forest"}
def nice(m): return NICE.get(m, m)

# ---------------------------------------------------------------------
# FIG 07: walk-forward actual vs predicted, 2 panels
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
classical = ["ARIMA", "ETS", "Hybrid_ARIMA_LSTM", "Stacking_Ensemble"]
mlmodels = ["RandomForest", "XGBoost", "SVR", "LSTM", "GRU"]

axes[0].plot(wf["Year"], wf["Actual"], color="black", lw=2.6, label="Actual", marker="o", ms=4, zorder=5)
for m in classical:
    axes[0].plot(wf["Year"], wf[m], color=MODEL_COLORS[m], lw=1.8, ls="--", marker="s", ms=3, label=nice(m))
axes[0].set_title("(a) Classical & Hybrid Models")
axes[0].set_ylabel("Renewables share of primary energy (%)")
axes[0].legend(fontsize=8.5, loc="upper left")
axes[0].set_xlabel("Year")

axes[1].plot(wf["Year"], wf["Actual"], color="black", lw=2.6, label="Actual", marker="o", ms=4, zorder=5)
for m in mlmodels:
    axes[1].plot(wf["Year"], wf[m], color=MODEL_COLORS[m], lw=1.8, ls="--", marker="s", ms=3, label=nice(m))
axes[1].set_title("(b) Machine-Learning & Deep-Learning Models")
axes[1].legend(fontsize=8.5, loc="upper left")
axes[1].set_xlabel("Year")

fig.savefig(f"{FIG}/fig08_walkforward_fit.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 08: metrics comparison — RMSE/MAE bars + R2 bars
# ---------------------------------------------------------------------
m_sorted = metrics.sort_values("RMSE")
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
x = np.arange(len(m_sorted))
width = 0.35
axes[0].bar(x - width/2, m_sorted["RMSE"], width, label="RMSE", color="#4c72b0")
axes[0].bar(x + width/2, m_sorted["MAE"], width, label="MAE", color="#dd8452")
axes[0].set_xticks(x); axes[0].set_xticklabels([nice(m) for m in m_sorted["Model"]], rotation=40, ha="right")
axes[0].set_ylabel("Error (percentage points)")
axes[0].set_title("(a) RMSE & MAE (lower is better)")
axes[0].legend()

colors_r2 = ["#2ca02c" if v >= 0 else "#d62728" for v in m_sorted["R2"]]
axes[1].bar(x, m_sorted["R2"], color=colors_r2)
axes[1].set_xticks(x); axes[1].set_xticklabels([nice(m) for m in m_sorted["Model"]], rotation=40, ha="right")
axes[1].set_ylabel("R² (hold-out 2010–2021)")
axes[1].set_title("(b) Coefficient of Determination")
axes[1].axhline(0, color="black", lw=0.8)

fig.savefig(f"{FIG}/fig09_metrics_comparison.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 09: forecast fan to 2035
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.2))
ax.plot(g["Year"], g["renew_share_primary_energy_pct"], color="black", lw=2.4, label="Historical (1965–2021)")
for m in list(MODEL_COLORS.keys()):
    ax.plot(future["Year"], future[m], color=MODEL_COLORS[m], lw=1.6, ls="--", label=nice(m))
ax.axvline(2021.5, color="gray", lw=0.8, ls=":")
ax.text(2022, ax.get_ylim()[0] + 0.5, " forecast →", fontsize=8.5, color="gray")
ax.set_ylabel("Renewables share of primary energy (%)")
ax.set_xlabel("Year")
ax.legend(fontsize=8, ncol=2, loc="upper left")
fig.savefig(f"{FIG}/fig10_forecast_2035.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 10: residual diagnostics for the best model (lowest RMSE)
# ---------------------------------------------------------------------
best_model = m_sorted.iloc[0]["Model"]
resid = wf["Actual"] - wf[best_model]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].axhline(0, color="black", lw=1)
axes[0].plot(wf["Year"], resid, marker="o", color="#4c72b0")
axes[0].set_title(f"(a) Residuals over time — {nice(best_model)}")
axes[0].set_ylabel("Residual (Actual − Predicted)")
axes[0].set_xlabel("Year")

axes[1].hist(resid, bins=8, color="#4c72b0", edgecolor="white", alpha=0.85)
axes[1].axvline(0, color="black", lw=1)
axes[1].set_title("(b) Residual distribution")
axes[1].set_xlabel("Residual")
axes[1].set_ylabel("Frequency")

fig.savefig(f"{FIG}/fig11_residual_diagnostics.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 11: Hybrid ARIMA-LSTM decomposition
# ---------------------------------------------------------------------
linear_fitted = np.load(f"{MODELS}/linear_fitted_full.npy")
resid_full = np.load(f"{MODELS}/resid_full.npy")
resid_future = np.load(f"{MODELS}/resid_future.npy")

n_lin = len(linear_fitted)
years_lin = g["Year"].values[-n_lin:]
years_future = future["Year"].values

fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.6), sharex=True)
axes[0].plot(g["Year"], g["renew_share_primary_energy_pct"], color="black", lw=2, label="Actual")
axes[0].plot(years_lin, linear_fitted, color="#1f77b4", lw=1.8, ls="--", label="ARIMA linear component $L_t$")
axes[0].plot(years_future, future["ARIMA"], color="#1f77b4", lw=1.4, ls=":", label="ARIMA forecast (extrapolated)")
axes[0].set_ylabel("Renewables share (%)")
axes[0].set_title("(a) Linear component $L_t$ (ARIMA) vs. actual series")
axes[0].legend(fontsize=8.5)

axes[1].axhline(0, color="black", lw=0.8)
axes[1].plot(years_lin, resid_full, color="#d62728", lw=1.6, marker="o", ms=3, label="Nonlinear residual $N_t = y_t - L_t$")
axes[1].plot(years_future, resid_future, color="#d62728", lw=1.4, ls=":", marker="s", ms=3, label="LSTM-forecasted residual $\\hat N_t$")
axes[1].set_ylabel("Residual (pp)")
axes[1].set_xlabel("Year")
axes[1].set_title("(b) Nonlinear residual component modelled by the LSTM sub-network")
axes[1].legend(fontsize=8.5)

fig.savefig(f"{FIG}/fig12_hybrid_decomposition.png")
plt.close(fig)

print("Best model (lowest walk-forward RMSE):", best_model)
print("Figures 7-11 generated.")
