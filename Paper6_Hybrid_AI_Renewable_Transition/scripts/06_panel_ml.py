import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

DATA = "/home/claude/work/processed"
MODELS = "/home/claude/work/models"

panel = pd.read_csv(f"{DATA}/country_panel.csv")
panel = panel.sort_values(["Entity", "Year"]).reset_index(drop=True)

# lag-1 autoregressive feature per country
panel["lag1_share"] = panel.groupby("Entity")["renew_share_electricity_pct"].shift(1)

FEATURES = ["wind_gen_twh", "hydro_gen_twh", "solar_gen_twh", "other_ren_gen_twh", "lag1_share", "Year"]
TARGET = "renew_share_electricity_pct"

model_df = panel.dropna(subset=FEATURES + [TARGET]).copy()
print("Panel modelling sample:", model_df.shape, "| countries:", model_df.Entity.nunique(),
      "| years:", model_df.Year.min(), "-", model_df.Year.max())

train = model_df[model_df["Year"] <= 2015]
test = model_df[model_df["Year"] > 2015]
print("Train:", train.shape, " Test:", test.shape)

Xtr, ytr = train[FEATURES], train[TARGET]
Xte, yte = test[FEATURES], test[TARGET]

rf = RandomForestRegressor(n_estimators=500, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
rf.fit(Xtr, ytr)
rf_pred = rf.predict(Xte)

xgb = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.85,
                    colsample_bytree=0.85, random_state=42, verbosity=0)
xgb.fit(Xtr, ytr)
xgb_pred = xgb.predict(Xte)

rows = []
for name, pred in [("RandomForest (panel)", rf_pred), ("XGBoost (panel)", xgb_pred)]:
    rmse = np.sqrt(mean_squared_error(yte, pred))
    mae = mean_absolute_error(yte, pred)
    mape = np.mean(np.abs((yte - pred) / yte.replace(0, np.nan))) * 100
    r2 = r2_score(yte, pred)
    rows.append({"Model": name, "RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R2": r2, "N_test": len(yte)})
panel_metrics = pd.DataFrame(rows)
panel_metrics.to_csv(f"{MODELS}/panel_metrics_table.csv", index=False)
print(panel_metrics.round(3).to_string(index=False))

# feature importances (average of RF & XGB, each normalised)
rf_imp = pd.Series(rf.feature_importances_, index=FEATURES, name="RandomForest")
xgb_imp = pd.Series(xgb.feature_importances_, index=FEATURES, name="XGBoost")
imp_df = pd.concat([rf_imp, xgb_imp], axis=1)
imp_df.to_csv(f"{MODELS}/panel_feature_importance.csv")
print("\nFeature importances:\n", imp_df.round(4))

test_out = test[["Entity", "Year", TARGET]].copy()
test_out["RF_pred"] = rf_pred
test_out["XGB_pred"] = xgb_pred
test_out.to_csv(f"{MODELS}/panel_test_predictions.csv", index=False)
print("\nSaved panel_metrics_table.csv, panel_feature_importance.csv, panel_test_predictions.csv")
