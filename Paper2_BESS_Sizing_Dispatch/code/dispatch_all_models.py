"""
Part B (extended): CVaR-informed dispatch reserve analysis across all four
quantile-forecasting models.
"""
import numpy as np
import pickle

with open("paper2_sizing_all_models.pkl", "rb") as f:
    all_results = pickle.load(f)

req_actual_art = np.load("paper2_sizing_all_models.npz")
req_actual = req_actual_art["req_actual"]
model_names = ["TFT-lite", "LSTM-Quantile", "CNN-GRU-Quantile", "XGBoost-Quantile"]

capacities = np.linspace(15, 45, 31)
dispatch_results = {}

for name in model_names:
    req_p50 = all_results[name]["req_p50"]
    req_p90 = all_results[name]["req_p90"]
    reserve_det = req_p50.copy()
    reserve_cvar = (req_p50 + req_p90) / 2.0

    def unserved(reserve_target, capacity_mwh):
        served = np.minimum(reserve_target, capacity_mwh)
        return np.clip(req_actual - served, 0, None)

    unserved_det = np.array([unserved(reserve_det, c).sum() for c in capacities])
    unserved_cvar = np.array([unserved(reserve_cvar, c).sum() for c in capacities])
    days_det = np.array([(unserved(reserve_det, c) > 0.01).sum() for c in capacities])
    days_cvar = np.array([(unserved(reserve_cvar, c) > 0.01).sum() for c in capacities])

    dispatch_results[name] = dict(unserved_det=unserved_det, unserved_cvar=unserved_cvar,
                                   days_det=days_det, days_cvar=days_cvar)

    plateau_idx = np.argmax(unserved_det == unserved_det[-1])
    plateau_capacity = capacities[plateau_idx]
    at_25 = np.argmin(np.abs(capacities - 25))
    at_40 = np.argmin(np.abs(capacities - 40))
    print(f"{name:20s}  unserved@25MWh: det={unserved_det[at_25]:7.1f}  cvar={unserved_cvar[at_25]:7.1f}   "
          f"unserved@40MWh: det={unserved_det[at_40]:7.1f}  cvar={unserved_cvar[at_40]:7.1f}   "
          f"det-plateau~{plateau_capacity:.0f}MWh")

np.savez("paper2_dispatch_all_models.npz", capacities=capacities,
         **{f"{name}__{k}": v for name, d in dispatch_results.items() for k, v in d.items()})

print("\nSaved multi-model dispatch results.")
