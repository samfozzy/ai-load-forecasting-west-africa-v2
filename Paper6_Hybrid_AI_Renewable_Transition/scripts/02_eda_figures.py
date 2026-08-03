import sys, os
sys.path.insert(0, "/home/claude/work/scripts")
from style import set_style, PALETTE
set_style()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

OUT = "/home/claude/work/figures"
os.makedirs(OUT, exist_ok=True)
DATA = "/home/claude/work/processed"

g = pd.read_csv(f"{DATA}/global_annual.csv")
panel = pd.read_csv(f"{DATA}/country_panel.csv")

# ---------------------------------------------------------------------
# FIG 01: Global renewable share of primary energy vs electricity (1965-2021)
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(g["Year"], g["renew_share_primary_energy_pct"], color=PALETTE["primary"], lw=2.2,
        label="Share of primary energy")
ax.plot(g["Year"], g["renew_share_electricity_pct"], color=PALETTE["electricity"], lw=2.2,
        label="Share of electricity generation")
ax.set_ylabel("Renewables share (%)")
ax.set_xlabel("Year")
ax.legend(loc="upper left")
ax.set_xlim(1965, 2021)
fig.savefig(f"{OUT}/fig01_global_share_trends.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 02: Stacked area — global electricity generation by renewable source
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
sources = ["hydro_gen_twh", "wind_gen_twh", "solar_gen_twh", "other_ren_gen_twh"]
labels = ["Hydropower", "Wind", "Solar", "Other renewables & bioenergy"]
colors = [PALETTE["hydro"], PALETTE["wind"], PALETTE["solar"], PALETTE["bio"]]
ax.stackplot(g["Year"], *[g[s] for s in sources], labels=labels, colors=colors, alpha=0.9)
ax.set_ylabel("Electricity generation (TWh)")
ax.set_xlabel("Year")
ax.legend(loc="upper left")
ax.set_xlim(1965, 2021)
fig.savefig(f"{OUT}/fig02_stacked_generation.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 03: Installed capacity growth — wind vs solar (GW) & geothermal (MW, secondary axis)
# ---------------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(7.2, 4.2))
ax1.plot(g["Year"], g["wind_capacity_gw"], color=PALETTE["wind"], lw=2.2, marker="o", ms=3, label="Wind capacity (GW)")
ax1.plot(g["Year"], g["solar_capacity_gw"], color=PALETTE["solar"], lw=2.2, marker="s", ms=3, label="Solar PV capacity (GW)")
ax1.set_ylabel("Installed capacity (GW)")
ax1.set_xlabel("Year")
ax2 = ax1.twinx()
ax2.plot(g["Year"], g["geothermal_capacity_mw"], color=PALETTE["geo"], lw=1.8, ls="--", label="Geothermal capacity (MW)")
ax2.set_ylabel("Geothermal capacity (MW)")
ax2.grid(False)
lines1, labs1 = ax1.get_legend_handles_labels()
lines2, labs2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labs1 + labs2, loc="upper left")
ax1.set_xlim(1995, 2021)
fig.savefig(f"{OUT}/fig03_capacity_growth.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 04: Top 15 countries by renewables share of electricity, 2021
# ---------------------------------------------------------------------
latest = panel[(panel["Year"] == 2021)].dropna(subset=["renew_share_electricity_pct"])
# require some minimum generation scale to avoid tiny-grid artefacts (>1 TWh total renewable gen)
latest = latest.copy()
latest["total_gen"] = latest[["wind_gen_twh","hydro_gen_twh","solar_gen_twh","other_ren_gen_twh"]].sum(axis=1)
latest = latest[latest["total_gen"] > 1]
top15 = latest.sort_values("renew_share_electricity_pct", ascending=False).head(15)

fig, ax = plt.subplots(figsize=(7.2, 5.2))
bars = ax.barh(top15["Entity"][::-1], top15["renew_share_electricity_pct"][::-1], color=PALETTE["total"], alpha=0.85)
ax.set_xlabel("Renewables share of electricity generation (%), 2021")
ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8.5)
ax.set_xlim(0, max(top15["renew_share_electricity_pct"]) * 1.15)
fig.savefig(f"{OUT}/fig04_top15_countries.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 05: Correlation heatmap of global annual feature set
# ---------------------------------------------------------------------
import seaborn as sns
cols = ["renew_share_primary_energy_pct","renew_share_electricity_pct","wind_gen_twh","hydro_gen_twh",
        "solar_gen_twh","other_ren_gen_twh","wind_capacity_gw","solar_capacity_gw","biofuel_prod_twh"]
corr = g[cols].corr()
nice_labels = ["Ren.%Primary","Ren.%Elec","Wind TWh","Hydro TWh","Solar TWh","Other TWh",
               "Wind GW","Solar GW","Biofuel TWh"]
fig, ax = plt.subplots(figsize=(6.8, 5.8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            xticklabels=nice_labels, yticklabels=nice_labels, ax=ax, cbar_kws={"label":"Pearson r"})
fig.savefig(f"{OUT}/fig05_correlation_heatmap.png")
plt.close(fig)

# ---------------------------------------------------------------------
# FIG 06: CAGR comparison by technology across two eras
# ---------------------------------------------------------------------
def cagr(series, years):
    s0, s1 = series.iloc[0], series.iloc[-1]
    n = years.iloc[-1] - years.iloc[0]
    if s0 <= 0 or n <= 0:
        return np.nan
    return (100 * ((s1 / s0) ** (1 / n) - 1))

periods = [(2000, 2010), (2010, 2021)]
techs = {"Hydro": "hydro_gen_twh", "Wind": "wind_gen_twh", "Solar": "solar_gen_twh", "Bioenergy/Other": "other_ren_gen_twh"}
rows = []
for name, col in techs.items():
    for (y0, y1) in periods:
        sub = g[(g["Year"] >= y0) & (g["Year"] <= y1)]
        rows.append({"Technology": name, "Period": f"{y0}-{y1}", "CAGR": cagr(sub[col], sub["Year"])})
cagr_df = pd.DataFrame(rows)
cagr_df.to_csv(f"{DATA}/cagr_table.csv", index=False)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
width = 0.35
techs_list = list(techs.keys())
x = np.arange(len(techs_list))
for i, (y0, y1) in enumerate(periods):
    vals = [cagr_df[(cagr_df.Technology==t) & (cagr_df.Period==f"{y0}-{y1}")]["CAGR"].values[0] for t in techs_list]
    ax.bar(x + (i - 0.5) * width, vals, width, label=f"{y0}-{y1}")
ax.set_xticks(x)
ax.set_xticklabels(techs_list)
ax.set_ylabel("Compound Annual Growth Rate (%)")
ax.legend()
ax.axhline(0, color="black", lw=0.8)
fig.savefig(f"{OUT}/fig06_cagr_comparison.png")
plt.close(fig)

print("EDA figures 1-6 generated.")
print(cagr_df)
