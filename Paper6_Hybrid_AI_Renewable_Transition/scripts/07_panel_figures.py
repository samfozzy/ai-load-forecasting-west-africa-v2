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

imp = pd.read_csv(f"{MODELS}/panel_feature_importance.csv", index_col=0)
test_pred = pd.read_csv(f"{MODELS}/panel_test_predictions.csv")
panel = pd.read_csv(f"{DATA}/country_panel.csv")

NICE_FEAT = {"wind_gen_twh": "Wind generation (TWh)", "hydro_gen_twh": "Hydro generation (TWh)",
             "solar_gen_twh": "Solar generation (TWh)", "other_ren_gen_twh": "Other renewables (TWh)",
             "lag1_share": "Lagged renewable\nelectricity share $(t{-}1)$", "Year": "Year (time trend)"}

# ---------------------------------------------------------------------
# FIG 12: feature importance (RF & XGBoost)
# ---------------------------------------------------------------------
imp2 = imp.rename(index=NICE_FEAT).sort_values("XGBoost")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
y = np.arange(len(imp2))
h = 0.35
ax.barh(y - h/2, imp2["RandomForest"], h, label="Random Forest", color="#2ca02c")
ax.barh(y + h/2, imp2["XGBoost"], h, label="XGBoost", color="#bcbd22")
ax.set_yticks(y); ax.set_yticklabels(imp2.index)
ax.set_xlabel("Relative feature importance (Gini / gain-based)")
ax.legend()
fig.savefig(f"{FIG}/fig13_feature_importance.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 13: predicted vs actual scatter (XGBoost, held-out 2016-2021)
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 6.0))
ax.scatter(test_pred["renew_share_electricity_pct"], test_pred["XGB_pred"], s=10, alpha=0.35, color="#bcbd22",
           edgecolor="none", label="Country-year observations")
lims = [0, 100]
ax.plot(lims, lims, color="black", lw=1.4, ls="--", label="45° perfect-fit line")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Actual renewables share of electricity (%)")
ax.set_ylabel("XGBoost-predicted share (%)")
ax.legend(loc="upper left")
fig.savefig(f"{FIG}/fig14_panel_scatter.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 14: cross-country distribution evolution (boxplot by snapshot year)
# ---------------------------------------------------------------------
snap_years = [1990, 2000, 2010, 2021]
snap = panel[panel["Year"].isin(snap_years)].dropna(subset=["renew_share_electricity_pct"])
data_by_year = [snap[snap["Year"] == y]["renew_share_electricity_pct"].values for y in snap_years]

fig, ax = plt.subplots(figsize=(7.5, 4.6))
bp = ax.boxplot(data_by_year, tick_labels=[str(y) for y in snap_years], patch_artist=True, showfliers=True,
                flierprops=dict(marker="o", markersize=2.5, alpha=0.4))
for patch, c in zip(bp["boxes"], ["#c7e9c0", "#a1d99b", "#74c476", "#31a354"]):
    patch.set_facecolor(c)
ax.set_ylabel("Renewables share of electricity generation (%)")
ax.set_xlabel("Year")
fig.savefig(f"{FIG}/fig15_distribution_evolution.png")
plt.close(fig)

print("Figures 12-14 generated.")
print("N countries per snapshot:", {y: len(d) for y, d in zip(snap_years, data_by_year)})
