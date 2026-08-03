import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 140})

results = pd.read_csv("paper4_results_table.csv")
art = np.load("paper4_test_predictions.npz")
attn = np.load("paper4_attention.npz")["mean_attn"]
y_test = art["y_test"]
peak = art["peak_mw"].item()
source = pd.read_csv("source_corpus.csv", parse_dates=["timestamp"])
target = pd.read_csv("ghana_target.csv", parse_dates=["timestamp"])

COLORS = {"TSFM-finetuned": "C0", "Reptile-adapted": "C3", "FromScratch": "C1",
          "Seasonal-naive": "gray", "TSFM-zeroshot": "C0", "Reptile-zeroshot": "C3"}

# ---- Figure 1: zero-shot comparison bars ----
fig, ax = plt.subplots(figsize=(7, 5.5))
zs = results[results["budget_days"] == 0]
bars = ax.bar(zs["strategy"], zs["RMSE"], color=[COLORS.get(s, "C2") for s in zs["strategy"]])
ax.set_ylabel("Test RMSE (MW)")
ax.set_title("Zero-shot / no-adaptation comparison on Ghana target")
ax.tick_params(axis="x", rotation=15)
for b, v in zip(bars, zs["RMSE"]):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig("fig1_zeroshot_comparison.png")
plt.close(fig)

# ---- Figure 2: few-shot sweep, RMSE vs budget (the key figure) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fs = results[results["budget_days"] > 0].copy()
for ax, metric, ylabel in zip(axes, ["RMSE", "MAPE"], ["RMSE (MW)", "MAPE (%)"]):
    for strat in ["TSFM-finetuned", "Reptile-adapted", "FromScratch"]:
        sub = fs[fs["strategy"] == strat].sort_values("budget_days")
        ax.plot(sub["budget_days"], sub[metric], "o-", label=strat, color=COLORS[strat], lw=2)
    zs_naive = results[(results["strategy"] == "Seasonal-naive")][metric].values[0]
    ax.axhline(zs_naive, color="gray", ls="--", lw=1, label="Seasonal-naive (no training)")
    zs_tsfm = results[(results["strategy"] == "TSFM-zeroshot")][metric].values[0]
    ax.axhline(zs_tsfm, color="C0", ls=":", lw=1, label="TSFM-zeroshot (no target data)")
    ax.set_xlabel("Few-shot training budget (days of Ghana target data)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    ax.legend(fontsize=7)
fig.suptitle("Few-shot data-scarcity sweep: does more target data change the ranking?")
fig.tight_layout()
fig.savefig("fig2_fewshot_sweep.png")
plt.close(fig)

# ---- Figure 3: sample forecast, TSFM-zeroshot vs actual ----
fig, axes = plt.subplots(2, 1, figsize=(11, 7))
for ax, day_idx in zip(axes, [40, 150]):
    actual = y_test[day_idx] * peak
    tsfm_pred_full = art["TSFM-finetuned__888"][day_idx] * peak
    ax.plot(actual, "k-", lw=2, label="Actual")
    ax.plot(tsfm_pred_full, "C0--", lw=1.8, label="TSFM-finetuned (full budget)")
    naive = np.roll(actual, 0)  # placeholder alignment not needed, just show actual/pred
    ax.set_title(f"Ghana target, test day {day_idx}")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Load (MW)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig3_sample_forecast.png")
plt.close(fig)

# ---- Figure 4: patch attention heatmap ----
fig, ax = plt.subplots(figsize=(6.5, 6))
im = ax.imshow(attn, cmap="viridis")
ax.set_xticks(range(7)); ax.set_yticks(range(7))
ax.set_xticklabels([f"P{i}\n({(7-i)*24}h ago)" for i in range(7)], fontsize=8)
ax.set_yticklabels([f"P{i}" for i in range(7)], fontsize=8)
ax.set_xlabel("Key patch (attended to)")
ax.set_ylabel("Query patch")
ax.set_title("TSFM patch self-attention, averaged over test set\n(P0 = 7 days before cutoff, same weekday)")
fig.colorbar(im, ax=ax, label="Attention weight")
fig.tight_layout()
fig.savefig("fig4_attention_heatmap.png")
plt.close(fig)

# ---- Figure 5: source corpus diversity ----
fig, ax = plt.subplots(figsize=(11, 5.5))
example_grids = [0, 5, 10, 15]
for g in example_grids:
    gdf = source[source["grid_id"] == g].iloc[:7*24]
    peak_g = gdf["peak_mw"].iloc[0]
    ax.plot(gdf["load_mw"].values / peak_g, label=f"Source grid {g} (peak {peak_g:.0f} MW)", lw=1.3)
ax.set_xlabel("Hour (one representative week)")
ax.set_ylabel("Load, normalized by that grid's own peak")
ax.set_title("Structural diversity of the source pretraining corpus (4 of 16 grids shown)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig5_source_corpus_diversity.png")
plt.close(fig)

# ---- Figure 6: Ghana calibration vs real published statistics ----
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
target["year"] = pd.to_datetime(target["timestamp"]).dt.year
sim_energy = target.groupby("year")["load_mw"].sum() / 1000
sim_peak = target.groupby("year")["load_mw"].max()
real_energy = {2024: 25269, 2025: 28339, 2026: 28992}
real_peak = {2024: 3952, 2025: 4338, 2026: 4642}
years = sorted(real_energy.keys())
axes[0].plot(years, [real_energy[y] for y in years], "ko-", label="Published (EC/GRIDCo)", lw=2)
axes[0].plot(sim_energy.index, sim_energy.values, "C0s--", label="Calibrated model", lw=2)
axes[0].set_ylabel("Annual electricity consumption (GWh)")
axes[0].set_title("Annual energy: model vs published statistics")
axes[0].legend(fontsize=8)
axes[1].plot(years, [real_peak[y] for y in years], "ko-", label="Published (EC/GRIDCo)", lw=2)
axes[1].plot(sim_peak.index, sim_peak.values, "C0s--", label="Calibrated model", lw=2)
axes[1].set_ylabel("System peak demand (MW)")
axes[1].set_title("Peak demand: model vs published statistics")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig6_ghana_calibration.png")
plt.close(fig)

# ---- Figure 7: per-horizon RMSE by strategy (full budget) ----
fig, ax = plt.subplots(figsize=(9, 5.5))
for strat, key in [("TSFM-finetuned", "TSFM-finetuned__888"), ("Reptile-adapted", "Reptile-adapted__888"),
                    ("FromScratch", "FromScratch__888")]:
    pred = art[key]
    per_hour_rmse = np.sqrt(np.mean((pred - y_test) ** 2, axis=0)) * peak
    ax.plot(range(24), per_hour_rmse, "o-", ms=3, label=strat, color=COLORS[strat])
ax.set_xlabel("Forecast horizon hour")
ax.set_ylabel("RMSE (MW)")
ax.set_title("Forecast error by horizon hour, full-budget models")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("fig7_rmse_by_horizon.png")
plt.close(fig)

# ---- Figure 8: summary heatmap, strategy x budget ----
fig, ax = plt.subplots(figsize=(9, 5.5))
pivot = fs.pivot(index="strategy", columns="budget_days", values="RMSE")
pivot = pivot.reindex(["TSFM-finetuned", "Reptile-adapted", "FromScratch"])
im = ax.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i,j]:.0f}", ha="center", va="center", fontsize=9)
ax.set_xlabel("Few-shot budget (days)")
ax.set_title("RMSE (MW) heatmap: strategy x budget")
fig.colorbar(im, ax=ax, label="RMSE (MW)")
fig.tight_layout()
fig.savefig("fig8_summary_heatmap.png")
plt.close(fig)

print("All 8 figures generated.")
