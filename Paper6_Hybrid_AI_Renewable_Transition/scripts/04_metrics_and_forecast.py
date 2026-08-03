import os, warnings, json
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd

np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)
tf.get_logger().setLevel("ERROR")

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Input

DATA = "/home/claude/work/processed"
MODELS = "/home/claude/work/models"

g = pd.read_csv(f"{DATA}/global_annual.csv")
series = g.set_index("Year")["renew_share_primary_energy_pct"].astype(float)
LAG = 4
ARIMA_ORDER = (0, 1, 0)   # selected in script 03 via AIC

wf = pd.read_csv(f"{MODELS}/walkforward_predictions.csv")

# ---------------------------------------------------------------------
# 1. Evaluation metrics on the walk-forward (2010-2021) hold-out
# ---------------------------------------------------------------------
model_cols = [c for c in wf.columns if c not in ("Year", "Actual")]
rows = []
for m in model_cols:
    y_true, y_pred = wf["Actual"].values, wf[m].values
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    rows.append({"Model": m, "RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R2": r2})
metrics = pd.DataFrame(rows).sort_values("RMSE")
metrics.to_csv(f"{MODELS}/metrics_table.csv", index=False)
print(metrics.round(4).to_string(index=False))

# ---------------------------------------------------------------------
# 2. Forward forecast 2022-2035, refit on the FULL 1965-2021 sample
# ---------------------------------------------------------------------
FULL = series.values.astype(float)
H = 14  # 2022..2035
future_years = list(range(2022, 2036))

future = {}

# --- ARIMA & ETS: native multi-step forecast ---
# Full-sample order+trend re-selection (incl. drift) via AIC, since the production
# extrapolation model should be allowed a drift term for a d>=1 series with a
# persistent historical trend (the walk-forward backtest above used a fixed order
# selected on the 1965-2009 window only, per standard rolling-origin practice).
best_aic_full, best_spec = np.inf, (ARIMA_ORDER, "n")
for p in range(0, 4):
    for d in range(0, 3):
        for q in range(0, 4):
            trend_opts = ["n", "c"] if d == 0 else (["n", "t"] if d == 1 else ["n"])
            for tr in trend_opts:
                try:
                    fit = ARIMA(FULL, order=(p, d, q), trend=tr).fit()
                    if fit.aic < best_aic_full:
                        best_aic_full, best_spec = fit.aic, ((p, d, q), tr)
                except Exception:
                    continue
ARIMA_ORDER_FULL, ARIMA_TREND_FULL = best_spec
print(f"Full-sample ARIMA re-selection: order={ARIMA_ORDER_FULL}, trend='{ARIMA_TREND_FULL}' (AIC={best_aic_full:.2f})")

arima_full = ARIMA(FULL, order=ARIMA_ORDER_FULL, trend=ARIMA_TREND_FULL).fit()
future["ARIMA"] = arima_full.forecast(H)

ets_full = ExponentialSmoothing(FULL, trend="add", damped_trend=True).fit()
future["ETS"] = ets_full.forecast(H)

# --- Recursive multi-step forecast for lag-feature ML models ---
def make_lags(values, lag=LAG):
    X, y = [], []
    for i in range(lag, len(values)):
        X.append(values[i - lag:i]); y.append(values[i])
    return np.array(X), np.array(y)

Xf, yf = make_lags(FULL, LAG)

rf_full = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42).fit(Xf, yf)
xgb_full = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                         colsample_bytree=0.9, random_state=42, verbosity=0).fit(Xf, yf)

def recursive_forecast(model, history, H, lag=LAG, scaler=None):
    hist = list(history)
    preds = []
    for _ in range(H):
        x_last = np.array(hist[-lag:]).reshape(1, -1)
        if scaler is not None:
            x_last = scaler.transform(x_last.reshape(-1,1)).reshape(1, lag)
            p_s = model.predict(x_last)[0]
            p = scaler.inverse_transform([[p_s]])[0][0]
        else:
            p = model.predict(x_last)[0]
        preds.append(p)
        hist.append(p)
    return np.array(preds)

future["RandomForest"] = recursive_forecast(rf_full, FULL, H)
future["XGBoost"] = recursive_forecast(xgb_full, FULL, H)

svr_scaler_full = MinMaxScaler().fit(FULL.reshape(-1, 1))
Xf_s = svr_scaler_full.transform(Xf.reshape(-1,1)).reshape(Xf.shape)
yf_s = svr_scaler_full.transform(yf.reshape(-1,1)).flatten()
svr_full = SVR(kernel="rbf", C=10, epsilon=0.01, gamma="scale").fit(Xf_s, yf_s)
future["SVR"] = recursive_forecast(svr_full, FULL, H, scaler=svr_scaler_full)

# --- Deep learning recursive forecasts ---
dl_scaler_full = MinMaxScaler().fit(FULL.reshape(-1, 1))
FULL_s = dl_scaler_full.transform(FULL.reshape(-1, 1)).flatten()
Xf_dl, yf_dl = make_lags(FULL_s, LAG)
Xf_dl = Xf_dl.reshape(-1, LAG, 1)

tf.keras.utils.set_random_seed(42)
lstm_full = Sequential([Input(shape=(LAG,1)), LSTM(16, activation="tanh"), Dense(8, activation="relu"), Dense(1)])
lstm_full.compile(optimizer="adam", loss="mse")
lstm_full.fit(Xf_dl, yf_dl, epochs=150, verbose=0)

tf.keras.utils.set_random_seed(42)
gru_full = Sequential([Input(shape=(LAG,1)), GRU(16, activation="tanh"), Dense(8, activation="relu"), Dense(1)])
gru_full.compile(optimizer="adam", loss="mse")
gru_full.fit(Xf_dl, yf_dl, epochs=150, verbose=0)

def recursive_forecast_dl(model, hist_scaled_full, H, lag, scaler):
    hist = list(hist_scaled_full)
    preds = []
    for _ in range(H):
        x_last = np.array(hist[-lag:]).reshape(1, lag, 1)
        p_s = model.predict(x_last, verbose=0)[0][0]
        p = scaler.inverse_transform([[p_s]])[0][0]
        preds.append(p)
        hist.append(p_s)
    return np.array(preds)

future["LSTM"] = recursive_forecast_dl(lstm_full, FULL_s, H, LAG, dl_scaler_full)
future["GRU"] = recursive_forecast_dl(gru_full, FULL_s, H, LAG, dl_scaler_full)

# --- Hybrid ARIMA-LSTM: linear ARIMA forecast + recursive residual-NN correction ---
linear_fitted_full = arima_full.fittedvalues
resid_full = FULL[-len(linear_fitted_full):] - linear_fitted_full
resid_scaler_full = MinMaxScaler().fit(resid_full.reshape(-1, 1))
resid_full_s = resid_scaler_full.transform(resid_full.reshape(-1, 1)).flatten()
Xr_f, yr_f = make_lags(resid_full_s, LAG)
Xr_f = Xr_f.reshape(-1, LAG, 1)

tf.keras.utils.set_random_seed(42)
resid_net_full = Sequential([Input(shape=(LAG,1)), LSTM(8, activation="tanh"), Dense(1)])
resid_net_full.compile(optimizer="adam", loss="mse")
resid_net_full.fit(Xr_f, yr_f, epochs=150, verbose=0)

resid_future_s = recursive_forecast_dl(resid_net_full, resid_full_s, H, LAG, resid_scaler_full)
future["Hybrid_ARIMA_LSTM"] = future["ARIMA"] + resid_future_s

# --- Stacking ensemble: meta-model trained on the 12 walk-forward points, applied to future base forecasts ---
base_for_stack = wf[["ARIMA", "XGBoost", "LSTM"]].values
meta_full = LinearRegression().fit(base_for_stack, wf["Actual"].values)
future_base_stack = np.column_stack([future["ARIMA"], future["XGBoost"], future["LSTM"]])
future["Stacking_Ensemble"] = meta_full.predict(future_base_stack)

future_df = pd.DataFrame(future)
future_df.insert(0, "Year", future_years)
future_df.to_csv(f"{MODELS}/future_forecast_2022_2035.csv", index=False)
print("\nForward forecast 2022-2035:")
print(future_df.round(3).to_string(index=False))

# also persist the linear/residual decomposition (for the hybrid diagram) and full-sample ARIMA fitted values
np.save(f"{MODELS}/linear_fitted_full.npy", linear_fitted_full)
np.save(f"{MODELS}/resid_full.npy", resid_full)
np.save(f"{MODELS}/resid_future.npy", resid_future_s)
print("\nSaved metrics_table.csv and future_forecast_2022_2035.csv")
