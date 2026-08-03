"""
Section 4 — Global univariate forecasting: comparative AI model bank
======================================================================
Target series : renew_share_primary_energy_pct  (World, 1965-2021, n=57)
Evaluation     : walk-forward (expanding window) one-step-ahead forecasts
                 over the hold-out period 2010-2021 (12 origins)
Forward horizon: iterative multi-step forecast to 2035 trained on the
                 full 1965-2021 sample.

Models
------
 1. ARIMA(p,d,q)                (statsmodels)          - classical linear
 2. Holt-Winters (ETS)          (statsmodels)          - classical linear
 3. Random Forest Regressor     (scikit-learn)         - ensemble ML
 4. XGBoost Regressor           (xgboost)              - gradient-boosted ML
 5. Support Vector Regression   (scikit-learn)         - kernel ML
 6. LSTM                        (Keras/TensorFlow)     - deep learning
 7. GRU                         (Keras/TensorFlow)     - deep learning
 8. Hybrid ARIMA-LSTM           (statsmodels + Keras)  - hybrid AI module
 9. Stacking Ensemble           (scikit-learn meta-lr) - hybrid AI module
"""
import os, warnings, json
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd

np.random.seed(42)
import random
random.seed(42)

import tensorflow as tf
tf.random.set_seed(42)
tf.get_logger().setLevel("ERROR")

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Input

DATA = "/home/claude/work/processed"
OUT_MODELS = "/home/claude/work/models"
os.makedirs(OUT_MODELS, exist_ok=True)

g = pd.read_csv(f"{DATA}/global_annual.csv")
series = g.set_index("Year")["renew_share_primary_energy_pct"].astype(float)

TRAIN_END = 2009          # train on 1965-2009
TEST_YEARS = list(range(2010, 2022))   # 12 one-step-ahead origins
LAG = 4                   # autoregressive window length

# ---------------------------------------------------------------------
# Helper: build supervised (lag) frame from a 1-D array
# ---------------------------------------------------------------------
def make_lags(values, lag=LAG):
    X, y = [], []
    for i in range(lag, len(values)):
        X.append(values[i - lag:i])
        y.append(values[i])
    return np.array(X), np.array(y)

def build_dense_nn_input(scaler, hist, lag=LAG):
    scaled = scaler.transform(hist.reshape(-1, 1)).flatten()
    return scaled[-lag:].reshape(1, lag, 1)

# ---------------------------------------------------------------------
# Containers for walk-forward predictions
# ---------------------------------------------------------------------
preds = {m: [] for m in
         ["ARIMA", "ETS", "RandomForest", "XGBoost", "SVR", "LSTM", "GRU", "Hybrid_ARIMA_LSTM"]}
actuals = []

import time
t_start = time.time()

# ---- Select ARIMA order ONCE on the first training window (AIC grid search),
#      then re-fit coefficients (not re-search order) on each expanding window.
first_hist = series[series.index <= TRAIN_END].values.astype(float)
best_aic, ARIMA_ORDER = np.inf, (1, 1, 1)
for p in range(0, 3):
    for d in range(0, 2):
        for q in range(0, 3):
            try:
                fit = ARIMA(first_hist, order=(p, d, q)).fit()
                if fit.aic < best_aic:
                    best_aic, ARIMA_ORDER = fit.aic, (p, d, q)
            except Exception:
                continue
print(f"Selected ARIMA order via AIC on 1965-{TRAIN_END}: {ARIMA_ORDER} (AIC={best_aic:.2f})  [{time.time()-t_start:.1f}s]")

for test_year in TEST_YEARS:
    hist = series[series.index <= test_year - 1].values.astype(float)   # history available
    actual = series.loc[test_year]
    actuals.append(actual)

    # ---------------- ARIMA (fixed order, refit coefficients each fold) ----------------
    try:
        best_fit = ARIMA(hist, order=ARIMA_ORDER).fit()
        fc = best_fit.forecast(1)[0]
        preds["ARIMA"].append(fc)
    except Exception as e:
        preds["ARIMA"].append(np.nan)

    # ---------------- ETS / Holt-Winters ----------------
    try:
        ets_fit = ExponentialSmoothing(hist, trend="add", damped_trend=True).fit()
        preds["ETS"].append(ets_fit.forecast(1)[0])
    except Exception:
        preds["ETS"].append(np.nan)

    # ---------------- Lag-feature ML models ----------------
    Xtr, ytr = make_lags(hist, LAG)
    x_last = hist[-LAG:].reshape(1, -1)

    rf = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42)
    rf.fit(Xtr, ytr)
    preds["RandomForest"].append(rf.predict(x_last)[0])

    xgb = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                        subsample=0.9, colsample_bytree=0.9, random_state=42, verbosity=0)
    xgb.fit(Xtr, ytr)
    preds["XGBoost"].append(xgb.predict(x_last)[0])

    svr_scaler = MinMaxScaler().fit(hist.reshape(-1, 1))
    Xtr_s = svr_scaler.transform(Xtr.reshape(-1,1)).reshape(Xtr.shape)
    ytr_s = svr_scaler.transform(ytr.reshape(-1, 1)).flatten()
    svr = SVR(kernel="rbf", C=10, epsilon=0.01, gamma="scale")
    svr.fit(Xtr_s, ytr_s)
    x_last_s = svr_scaler.transform(x_last.reshape(-1,1)).reshape(x_last.shape)
    pred_svr_s = svr.predict(x_last_s)[0]
    preds["SVR"].append(svr_scaler.inverse_transform([[pred_svr_s]])[0][0])

    # ---------------- Deep learning: LSTM & GRU ----------------
    dl_scaler = MinMaxScaler().fit(hist.reshape(-1, 1))
    hist_s = dl_scaler.transform(hist.reshape(-1, 1)).flatten()
    Xtr_dl, ytr_dl = make_lags(hist_s, LAG)
    Xtr_dl = Xtr_dl.reshape(-1, LAG, 1)
    x_last_dl = hist_s[-LAG:].reshape(1, LAG, 1)

    tf.keras.utils.set_random_seed(42)
    lstm = Sequential([Input(shape=(LAG, 1)), LSTM(16, activation="tanh"), Dense(8, activation="relu"), Dense(1)])
    lstm.compile(optimizer="adam", loss="mse")
    lstm.fit(Xtr_dl, ytr_dl, epochs=60, verbose=0)
    pred_lstm_s = lstm.predict(x_last_dl, verbose=0)[0][0]
    preds["LSTM"].append(dl_scaler.inverse_transform([[pred_lstm_s]])[0][0])

    tf.keras.utils.set_random_seed(42)
    gru = Sequential([Input(shape=(LAG, 1)), GRU(16, activation="tanh"), Dense(8, activation="relu"), Dense(1)])
    gru.compile(optimizer="adam", loss="mse")
    gru.fit(Xtr_dl, ytr_dl, epochs=60, verbose=0)
    pred_gru_s = gru.predict(x_last_dl, verbose=0)[0][0]
    preds["GRU"].append(dl_scaler.inverse_transform([[pred_gru_s]])[0][0])

    # ---------------- Hybrid ARIMA-LSTM ----------------
    # Linear component = ARIMA in-sample fit + 1-step forecast (already computed as best_fit)
    try:
        linear_fitted = best_fit.fittedvalues  # in-sample linear component
        # pad to same length as hist (ARIMA with differencing loses initial obs)
        resid = hist[-len(linear_fitted):] - linear_fitted
        resid_scaler = MinMaxScaler().fit(resid.reshape(-1, 1))
        resid_s = resid_scaler.transform(resid.reshape(-1, 1)).flatten()
        if len(resid_s) > LAG + 3:
            Xr, yr = make_lags(resid_s, LAG)
            Xr = Xr.reshape(-1, LAG, 1)
            tf.keras.utils.set_random_seed(42)
            resid_net = Sequential([Input(shape=(LAG, 1)), LSTM(8, activation="tanh"), Dense(1)])
            resid_net.compile(optimizer="adam", loss="mse")
            resid_net.fit(Xr, yr, epochs=60, verbose=0)
            x_last_r = resid_s[-LAG:].reshape(1, LAG, 1)
            pred_resid_s = resid_net.predict(x_last_r, verbose=0)[0][0]
            pred_resid = resid_scaler.inverse_transform([[pred_resid_s]])[0][0]
            preds["Hybrid_ARIMA_LSTM"].append(fc + pred_resid)
        else:
            preds["Hybrid_ARIMA_LSTM"].append(fc)
    except Exception:
        preds["Hybrid_ARIMA_LSTM"].append(fc if not np.isnan(fc) else np.nan)

    print(f"Year {test_year}: actual={actual:.3f} | " +
          " | ".join(f"{k}={v[-1]:.3f}" for k, v in preds.items()))

# ---------------------------------------------------------------------
# Stacking ensemble (meta-model over ARIMA, XGBoost, LSTM walk-forward preds)
# ---------------------------------------------------------------------
base_for_stack = np.column_stack([preds["ARIMA"], preds["XGBoost"], preds["LSTM"]])
meta = LinearRegression()
# leave-one-out fit of the meta-model over the 12 walk-forward points (still genuine held-out combination)
stack_preds = []
for i in range(len(actuals)):
    idx = [j for j in range(len(actuals)) if j != i]
    meta.fit(base_for_stack[idx], np.array(actuals)[idx])
    stack_preds.append(meta.predict(base_for_stack[i].reshape(1, -1))[0])
preds["Stacking_Ensemble"] = stack_preds

results = pd.DataFrame(preds)
results.insert(0, "Year", TEST_YEARS)
results.insert(1, "Actual", actuals)
results.to_csv(f"{OUT_MODELS}/walkforward_predictions.csv", index=False)
print("\nSaved walk-forward predictions.")
print(results.round(3).to_string())
