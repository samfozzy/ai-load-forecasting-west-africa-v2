import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle

plt.rcParams.update({"font.size": 10, "figure.dpi": 140})
MODEL_NAMES = ["TFT-lite", "LSTM-Quantile", "CNN-GRU-Quantile", "XGBoost-Quantile"]
COLORS = {"TFT-lite": "C0", "LSTM-Quantile": "C1", "CNN-GRU-Quantile": "C2", "XGBoost-Quantile": "C3"}

comp = pd.read_csv("paper2_model_comparison.csv", index_col=0)
art = np.load("paper2_all_model_forecasts.npz")
y_test = art["y_test"]
sizing_npz = np.load("paper2_sizing_all_models.npz")
with open("paper2_sizing_all_models.pkl", "rb") as f:
    sizing_pkl = pickle.load(f)
dispatch_npz = np.load("paper2_dispatch_all_models.npz")

# ---- Figure 1: Model comparison bar charts (4-panel) ----
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
metrics = [("avg_pinball", "Average pinball loss (MW)", axes[0,0]),
           ("coverage_80", "80% interval coverage (%)", axes[0,1]),
           ("sharpness", "Sharpness: mean p90-p10 width (MW)", axes[1,0]),
           ("winkler_score", "Winkler (interval) score", axes[1,1])]
for col, ylabel, ax in metrics:
    vals = comp[col]
    bars = ax.bar(vals.index, vals.values, color=[COLORS[m] for m in vals.index])
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    if col == "coverage_80":
        ax.axhline(80, color="k", ls="--", lw=1, label="nominal 80%")
        ax.legend(fontsize=7)
    for b, v in zip(bars, vals.values):
        ax.text(b.get_x()+b.get_width()/2, v, f"{v:.2f}" if col!="coverage_80" else f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8)
fig.suptitle("Probabilistic forecast quality across four models (test set)")
fig.tight_layout()
fig.savefig("fig1_model_comparison_bars.png")
plt.close(fig)

# ---- Figure 2: Calibration / reliability diagram ----
fig, ax = plt.subplots(figsize=(6, 6))
nominal = np.array([0.1, 0.5, 0.9])
for name in MODEL_NAMES:
    forecast = art[name]
    p10, p50, p90 = forecast[...,0], forecast[...,1], forecast[...,2]
    emp10 = np.mean(y_test <= p10)
    emp50 = np.mean(y_test <= p50)
    emp90 = np.mean(y_test <= p90)
    ax.plot(nominal, [emp10, emp50, emp90], "o-", color=COLORS[name], label=name, ms=7)
ax.plot([0,1],[0,1], "k--", lw=1, label="Perfect calibration")
ax.set_xlabel("Nominal quantile level")
ax.set_ylabel("Empirical coverage (fraction of actuals below forecast quantile)")
ax.set_title("Calibration (reliability) diagram, all four models")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig2_calibration_diagram.png")
plt.close(fig)

# ---- Figure 3: Sample-day quantile forecast comparison, 4-panel (one per model) ----
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
day_idx = 40
for ax, name in zip(axes.flat, MODEL_NAMES):
    forecast = art[name]
    p10, p50, p90 = forecast[day_idx,:,0], forecast[day_idx,:,1], forecast[day_idx,:,2]
    ax.fill_between(range(24), p10, p90, alpha=0.25, color=COLORS[name], label="10-90% band")
    ax.plot(p50, color=COLORS[name], lw=2, label="Median (p50)")
    ax.plot(y_test[day_idx], "k-", lw=1.8, label="Actual")
    ax.set_title(name)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Net load (MW)")
    ax.legend(fontsize=7)
fig.suptitle(f"Day-ahead quantile forecasts, test day {day_idx}, all four models")
fig.tight_layout()
fig.savefig("fig3_sample_day_quantile_forecasts.png")
plt.close(fig)

# ---- Figure 4: Second sample day (rainy-season-like) ----
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
day_idx2 = 110
for ax, name in zip(axes.flat, MODEL_NAMES):
    forecast = art[name]
    p10, p50, p90 = forecast[day_idx2,:,0], forecast[day_idx2,:,1], forecast[day_idx2,:,2]
    ax.fill_between(range(24), p10, p90, alpha=0.25, color=COLORS[name], label="10-90% band")
    ax.plot(p50, color=COLORS[name], lw=2, label="Median (p50)")
    ax.plot(y_test[day_idx2], "k-", lw=1.8, label="Actual")
    ax.set_title(name)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Net load (MW)")
    ax.legend(fontsize=7)
fig.suptitle(f"Day-ahead quantile forecasts, test day {day_idx2}, all four models")
fig.tight_layout()
fig.savefig("fig4_sample_day2_quantile_forecasts.png")
plt.close(fig)

# ---- Figure 5: Sizing reliability curves, all 4 models ----
fig, ax = plt.subplots(figsize=(8, 6))
capacities = sizing_npz["capacities"]
for name in MODEL_NAMES:
    curve = sizing_pkl[name]["curve"]
    ax.plot(capacities, curve*100, color=COLORS[name], lw=2, label=name)
ax.axhline(90, color="gray", ls=":", lw=1, label="90% target")
ax.axvline(25, color="green", ls=":", lw=1, label="nameplate 25 MWh")
ax.set_xlabel("Candidate usable BESS energy capacity (MWh)")
ax.set_ylabel("Realized reliability (%)")
ax.set_title("BESS sizing reliability curves, all four forecasting models")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig5_sizing_reliability_all_models.png")
plt.close(fig)

# ---- Figure 6: Deterministic vs probabilistic sizing capacity, grouped bar ----
fig, ax = plt.subplots(figsize=(8, 5.5))
x = np.arange(len(MODEL_NAMES))
width = 0.35
cap_det = [sizing_pkl[m]["cap_det"] for m in MODEL_NAMES]
cap_prob = [sizing_pkl[m]["cap_prob"] for m in MODEL_NAMES]
rel_det = [sizing_pkl[m]["rel_det"]*100 for m in MODEL_NAMES]
rel_prob = [sizing_pkl[m]["rel_prob"]*100 for m in MODEL_NAMES]
b1 = ax.bar(x - width/2, cap_det, width, label="Deterministic-sized (MWh)", color="C1")
b2 = ax.bar(x + width/2, cap_prob, width, label="Probabilistic-sized (MWh)", color="C0")
for b, r in zip(b1, rel_det):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{r:.0f}%", ha="center", fontsize=8, color="C1")
for b, r in zip(b2, rel_prob):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{r:.0f}%", ha="center", fontsize=8, color="C0")
ax.set_xticks(x); ax.set_xticklabels(MODEL_NAMES, rotation=15)
ax.set_ylabel("Candidate capacity (MWh)")
ax.set_title("Sizing capacity by model (labels show realized reliability %)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig6_sizing_capacity_by_model.png")
plt.close(fig)

# ---- Figure 7: Dispatch shortfall vs capacity, all 4 models (2x2) ----
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
caps_d = dispatch_npz["capacities"]
for ax, name in zip(axes.flat, MODEL_NAMES):
    ud = dispatch_npz[f"{name}__unserved_det"]
    uc = dispatch_npz[f"{name}__unserved_cvar"]
    ax.plot(caps_d, ud, "C1-o", ms=3, label="Deterministic (p50)")
    ax.plot(caps_d, uc, "C0-o", ms=3, label="CVaR-informed")
    ax.set_title(name)
    ax.set_xlabel("Capacity (MWh)")
    ax.set_ylabel("Total unserved energy (MWh)")
    ax.legend(fontsize=7)
fig.suptitle("Dispatch reserve policy comparison, all four forecasting models")
fig.tight_layout()
fig.savefig("fig7_dispatch_all_models.png")
plt.close(fig)

# ---- Figure 8: Required energy scatter, best (CNN-GRU) vs worst (LSTM) model ----
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, name in zip(axes, ["CNN-GRU-Quantile", "LSTM-Quantile"]):
    req_p50 = sizing_pkl[name]["req_p50"]
    req_p90 = sizing_pkl[name]["req_p90"]
    req_actual = sizing_npz["req_actual"]
    ax.scatter(req_p50, req_actual, s=14, alpha=0.6, color="C1", label="p50 forecast")
    ax.scatter(req_p90, req_actual, s=14, alpha=0.6, color="C0", label="p90 forecast")
    lims = [0, max(req_actual.max(), req_p90.max())+2]
    ax.plot(lims, lims, "k--", lw=1, label="Perfect forecast")
    ax.set_xlabel("Forecast-implied required energy (MWh)")
    ax.set_ylabel("Actual required energy (MWh)")
    ax.set_title(name)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("fig8_required_energy_scatter_comparison.png")
plt.close(fig)

# ---- Figure 9: Radar chart summarizing normalized model performance ----
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
criteria = ["Pinball\n(lower better)", "Coverage-80\nerror (lower)", "Sharpness\n(lower better)",
            "Winkler\n(lower better)", "Median RMSE\n(lower better)"]
n = len(criteria)
angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
angles += angles[:1]

def normalize_inv(vals):
    vals = np.array(vals, dtype=float)
    return 1 - (vals - vals.min())/(vals.max()-vals.min()+1e-9)

pinball_n = normalize_inv(comp["avg_pinball"].values)
cov_err_n = normalize_inv(np.abs(comp["coverage_80"].values - 80))
sharp_n = normalize_inv(comp["sharpness"].values)
winkler_n = normalize_inv(comp["winkler_score"].values)
rmse_n = normalize_inv(comp["rmse_median"].values)

for i, name in enumerate(comp.index):
    vals = [pinball_n[i], cov_err_n[i], sharp_n[i], winkler_n[i], rmse_n[i]]
    vals += vals[:1]
    ax.plot(angles, vals, color=COLORS[name], linewidth=2, label=name)
    ax.fill(angles, vals, color=COLORS[name], alpha=0.08)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(criteria, fontsize=8)
ax.set_yticklabels([])
ax.set_title("Normalized multi-criteria model comparison\n(larger area = better across criteria)")
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
fig.tight_layout()
fig.savefig("fig9_radar_comparison.png")
plt.close(fig)

print("All 9 Paper 2 figures generated.")
