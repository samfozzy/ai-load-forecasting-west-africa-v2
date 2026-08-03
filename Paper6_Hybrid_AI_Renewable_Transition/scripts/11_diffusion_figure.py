import sys, json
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
with open(f"{MODELS}/logistic_diffusion.json") as f:
    res = json.load(f)

def logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))

years_fine = np.linspace(1995, 2035, 400)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, (tech, col, color) in zip(axes, [("Wind", "wind_capacity_gw", PALETTE["wind"]),
                                           ("Solar", "solar_capacity_gw", PALETTE["solar"])]):
    d = g.dropna(subset=[col])
    ax.scatter(d["Year"], d[col], s=18, color=color, label="Observed capacity", zorder=3)
    r_ = res[tech]
    fitted = logistic(years_fine, r_["K_GW"], r_["r"], r_["t0"])
    ax.plot(years_fine, fitted, color="black", lw=1.8, ls="--", label="Fitted logistic curve")
    ax.axhline(r_["K_GW"], color="gray", lw=1, ls=":")
    ax.text(1996, r_["K_GW"]*0.97, f"K = {r_['K_GW']:.0f} GW (saturation)", fontsize=8, color="gray", va="top")
    ax.set_title(f"{tech} capacity")
    ax.set_xlabel("Year")
    ax.set_ylabel("Installed capacity (GW)")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.set_xlim(1995, 2035)

fig.savefig(f"{FIG}/fig16_logistic_diffusion.png")
plt.close(fig)
print("Fig 16 generated.")
