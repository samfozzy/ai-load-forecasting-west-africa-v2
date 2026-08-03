"""
Part A (extended): BESS sizing reliability analysis across all four
quantile-forecasting models, to test whether the model that forecasts best
statistically also produces the best downstream sizing decision.
"""
import numpy as np
import pandas as pd

BESS_POWER_MW = 15.0
CEILING_MW = 62.0
EVE_SLICE = slice(17, 23)
RTE_DISCHARGE_SIDE = np.sqrt(0.978)
TARGET_PCT = 90

art = np.load("paper2_all_model_forecasts.npz")
y = art["y_test"]
model_names = ["TFT-lite", "LSTM-Quantile", "CNN-GRU-Quantile", "XGBoost-Quantile"]

def required_energy(net_load_profile):
    deficit = np.clip(net_load_profile[:, EVE_SLICE] - CEILING_MW, 0, None)
    hourly_discharge = np.minimum(deficit, BESS_POWER_MW)
    return hourly_discharge.sum(axis=1)

req_actual = required_energy(y)

all_results = {}
capacities = np.linspace(5, 45, 81)

for name in model_names:
    forecast = art[name]  # (n_test, 24, 3) = [p10, p50, p90]
    p10, p50, p90 = forecast[..., 0], forecast[..., 1], forecast[..., 2]
    req_p10 = required_energy(p10)
    req_p50 = required_energy(p50)
    req_p90 = required_energy(p90)

    cap_det = np.percentile(req_p50, TARGET_PCT) / RTE_DISCHARGE_SIDE
    cap_prob = np.percentile(req_p90, TARGET_PCT) / RTE_DISCHARGE_SIDE

    def realized_reliability(capacity_mwh):
        return np.mean(req_actual <= capacity_mwh * RTE_DISCHARGE_SIDE)

    rel_det = realized_reliability(cap_det)
    rel_prob = realized_reliability(cap_prob)
    curve = np.array([realized_reliability(c) for c in capacities])

    all_results[name] = dict(req_p10=req_p10, req_p50=req_p50, req_p90=req_p90,
                              cap_det=cap_det, cap_prob=cap_prob,
                              rel_det=rel_det, rel_prob=rel_prob, curve=curve,
                              corr_p50=np.corrcoef(req_p50, req_actual)[0, 1],
                              corr_p90=np.corrcoef(req_p90, req_actual)[0, 1])

    print(f"{name:20s}  cap_det={cap_det:6.2f} MWh (rel={rel_det*100:5.1f}%)   "
          f"cap_prob={cap_prob:6.2f} MWh (rel={rel_prob*100:5.1f}%)   "
          f"corr(p50,actual)={all_results[name]['corr_p50']:.3f}")

nameplate_rel = np.mean(req_actual <= 25.0 * RTE_DISCHARGE_SIDE)
print(f"\nProject nameplate (25 MWh) realized reliability: {nameplate_rel*100:.1f}%")
print(f"Mean actual required energy: {req_actual.mean():.2f} MWh, std {req_actual.std():.2f} MWh")

np.savez("paper2_sizing_all_models.npz", capacities=capacities, req_actual=req_actual,
         nameplate_rel=nameplate_rel,
         **{f"{name}__{k}": v for name, d in all_results.items() for k, v in d.items()
            if not isinstance(v, dict)})

import pickle
with open("paper2_sizing_all_models.pkl", "wb") as f:
    pickle.dump(all_results, f)

print("\nSaved multi-model sizing results.")
