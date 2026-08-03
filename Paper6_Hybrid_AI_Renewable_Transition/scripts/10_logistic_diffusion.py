import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

DATA = "/home/claude/work/processed"
MODELS = "/home/claude/work/models"

g = pd.read_csv(f"{DATA}/global_annual.csv")

def logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))

results = {}
for tech, col, cap_guess in [("Wind", "wind_capacity_gw", 3000), ("Solar", "solar_capacity_gw", 4000)]:
    d = g.dropna(subset=[col])
    t = d["Year"].values.astype(float)
    y = d[col].values.astype(float)
    t0_guess = t[np.argmin(np.abs(y - y.max()/2))] if (y.max() > 0) else t.mean()
    p0 = [cap_guess, 0.25, t0_guess]
    try:
        popt, _ = curve_fit(logistic, t, y, p0=p0, maxfev=20000)
        K, r, t0 = popt
        proj = {yr: float(logistic(yr, K, r, t0)) for yr in [2025, 2030, 2035]}
        results[tech] = {"K_GW": K, "r": r, "t0": t0, "proj": proj,
                          "last_actual_year": int(t.max()), "last_actual_value": float(y[-1])}
        print(f"{tech}: K={K:.1f} GW, r={r:.4f}, t0={t0:.1f} | proj2025={proj[2025]:.1f} "
              f"proj2030={proj[2030]:.1f} proj2035={proj[2035]:.1f}")
    except Exception as e:
        print(tech, "fit failed:", e)

import json
with open(f"{MODELS}/logistic_diffusion.json", "w") as f:
    json.dump(results, f, indent=2)
