import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 140})

r_pignn = np.load("result_pignn.npz")
r_gnn = np.load("result_gnn_abl.npz")
r_lstm = np.load("result_lstm.npz")
r_cnn = np.load("result_cnnlstm.npz")
r_scarce = np.load("result_data_scarcity.npz")
r_strat = np.load("result_data_scarcity_stratified.npz")
y_test = r_pignn["y_test"]  # (n, 24, 20)
phys_ref = r_pignn["phys_ref_test"]

MODELS = {"PI-GNN": r_pignn["pred"], "GNN-ablation": r_gnn["pred"], "LSTM": r_lstm["pred"], "CNN-LSTM": r_cnn["pred"]}
COLORS = {"PI-GNN": "C0", "GNN-ablation": "C3", "LSTM": "C1", "CNN-LSTM": "C2"}


def rmse(pred, y): return np.sqrt(np.mean((pred - y) ** 2))
def mae(pred, y): return np.mean(np.abs(pred - y))
def mape(pred, y): return np.mean(np.abs(pred - y) / np.maximum(np.abs(y), 0.05)) * 100


# ---- Figure 1: model comparison bars (4-panel) ----
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
names = list(MODELS.keys())
rmses = [rmse(MODELS[n], y_test) for n in names]
maes = [mae(MODELS[n], y_test) for n in names]
mapes = [mape(MODELS[n], y_test) for n in names]
prmses = [rmse(MODELS[n], phys_ref) for n in names]
for ax, vals, title in zip(axes.flat, [rmses, maes, mapes, prmses],
                             ["RMSE (MW)", "MAE (MW)", "MAPE (%)", "Physics-consistency RMSE (MW)"]):
    bars = ax.bar(names, vals, color=[COLORS[n] for n in names])
    ax.set_ylabel(title)
    ax.tick_params(axis="x", rotation=15)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if v < 10 else f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8)
fig.suptitle("Four-model comparison: zone-level agrivoltaic load forecast accuracy (test set)")
fig.tight_layout()
fig.savefig("fig1_model_comparison_bars.png")
plt.close(fig)

# ---- Figure 2: zone graph visualization ----
edge_df = pd.read_csv("niger_zone_graph_edges.csv")
fig, ax = plt.subplots(figsize=(7, 6))
coords = {i: (i % 5, i // 5) for i in range(20)}
for _, row in edge_df.iterrows():
    x1, y1 = coords[row["src"]]
    x2, y2 = coords[row["dst"]]
    ax.plot([x1, x2], [y1, y2], "gray", lw=1.2, zorder=1)
xs = [coords[i][0] for i in range(20)]
ys = [coords[i][1] for i in range(20)]
ax.scatter(xs, ys, s=600, color="C0", zorder=2, edgecolor="k")
for i in range(20):
    ax.text(coords[i][0], coords[i][1], str(i), ha="center", va="center", color="white", fontsize=9, zorder=3)
ax.set_title("Zone adjacency graph, 20 zones on a 4x5 grid\n(shared canal/feeder runs and meteorological adjacency)")
ax.set_xticks([]); ax.set_yticks([])
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("fig2_zone_graph.png")
plt.close(fig)

# ---- Figure 3: sample zone forecast, all 4 models, 2 days ----
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
day_idx = 50
zone_show = 8
for ax, name in zip(axes.flat, MODELS.keys()):
    pred = MODELS[name][day_idx, :, zone_show]
    actual = y_test[day_idx, :, zone_show]
    ax.plot(actual, "k-", lw=2, label="Actual")
    ax.plot(pred, color=COLORS[name], lw=1.8, ls="--", label=name)
    ax.set_title(f"{name}, zone {zone_show}, test day {day_idx}")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Zone demand (MW)")
    ax.legend(fontsize=8)
fig.suptitle("Day-ahead zone-level demand forecast, all four models")
fig.tight_layout()
fig.savefig("fig3_sample_zone_forecast.png")
plt.close(fig)

# ---- Figure 4: gate values spatial heatmap ----
gate_avg = r_pignn["gate_avg"]
grid = gate_avg.reshape(4, 5)
fig, ax = plt.subplots(figsize=(7, 5.5))
im = ax.imshow(grid, cmap="viridis", vmin=gate_avg.min() - 0.002, vmax=gate_avg.max() + 0.002)
for r in range(4):
    for c in range(5):
        ax.text(c, r, f"{grid[r,c]:.3f}", ha="center", va="center", color="white", fontsize=9)
ax.set_title("PI-GNN self-vs-neighbor gate value by zone\n(lower = more reliance on graph neighbors)")
ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=ax, label="Gate value (self-feature weight)")
fig.tight_layout()
fig.savefig("fig4_gate_heatmap.png")
plt.close(fig)

# ---- Figure 5: data scarcity comparison ----
fig, ax = plt.subplots(figsize=(8, 6))
labels = ["Full training set\n(761 days)", "Recency-biased scarce\n(190 days, 1 season)", "Stratified scarce\n(191 days, full-year spread)"]
pignn_vals = [rmse(r_pignn["pred"], y_test), float(r_scarce["rmse_pignn_s"]), float(r_strat["rmse_pignn_st"])]
gnn_vals = [rmse(r_gnn["pred"], y_test), float(r_scarce["rmse_gnn_abl_s"]), float(r_strat["rmse_gnn_abl_st"])]
x = np.arange(len(labels))
width = 0.35
b1 = ax.bar(x - width/2, pignn_vals, width, label="PI-GNN (physics-informed)", color="C0")
b2 = ax.bar(x + width/2, gnn_vals, width, label="GNN-ablation (no physics loss)", color="C3")
for b, v in zip(b1, pignn_vals):
    ax.text(b.get_x()+b.get_width()/2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
for b, v in zip(b2, gnn_vals):
    ax.text(b.get_x()+b.get_width()/2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Test-set RMSE (MW)")
ax.set_title("Physics-informed loss value depends on training data's seasonal representativeness")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("fig5_data_scarcity_comparison.png")
plt.close(fig)

# ---- Figure 6: seasonal irrigation/cooling load physics pattern ----
df = pd.read_csv("niger_agrivoltaic_dataset.csv", parse_dates=["timestamp"])
z0 = df[df["zone"] == 0].set_index("timestamp")
daily = z0[["irrigation_mw", "cooling_mw", "pv_mw"]].resample("D").mean()
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(daily.index, daily["irrigation_mw"], label="Irrigation pumping load (zone 0)", color="C4", lw=1)
ax.plot(daily.index, daily["cooling_mw"], label="Greenhouse cooling load (zone 0)", color="C5", lw=1)
ax.set_ylabel("Daily mean load (MW)")
ax.set_title("Physics-driven seasonal load patterns: crop-cycle irrigation demand vs temperature-driven cooling")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("fig6_seasonal_physics_pattern.png")
plt.close(fig)

# ---- Figure 7: RMSE by forecast horizon hour ----
fig, ax = plt.subplots(figsize=(9, 5.5))
for name in MODELS:
    pred = MODELS[name]
    per_hour_rmse = np.sqrt(np.mean((pred - y_test) ** 2, axis=(0, 2)))
    ax.plot(range(24), per_hour_rmse, marker="o", ms=3, label=name, color=COLORS[name])
ax.set_xlabel("Forecast horizon hour")
ax.set_ylabel("RMSE (MW), averaged across zones and test days")
ax.set_title("Forecast error by horizon hour, all four models")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("fig7_rmse_by_horizon.png")
plt.close(fig)

# ---- Figure 8: predicted vs actual scatter, best model ----
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, name in zip(axes, ["PI-GNN", "CNN-LSTM"]):
    pred_flat = MODELS[name].flatten()
    y_flat = y_test.flatten()
    idx_sample = np.random.default_rng(0).choice(len(pred_flat), 4000, replace=False)
    ax.scatter(y_flat[idx_sample], pred_flat[idx_sample], s=4, alpha=0.3, color=COLORS[name])
    lims = [0, max(y_flat.max(), pred_flat.max())]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlabel("Actual zone demand (MW)")
    ax.set_ylabel("Predicted zone demand (MW)")
    ax.set_title(name)
fig.tight_layout()
fig.savefig("fig8_pred_vs_actual_scatter.png")
plt.close(fig)

print("All 8 figures generated.")
