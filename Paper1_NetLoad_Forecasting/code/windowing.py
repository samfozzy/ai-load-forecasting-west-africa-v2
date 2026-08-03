import numpy as np
import pandas as pd

LOOKBACK = 168   # 1 week of hourly history
HORIZON = 24     # day-ahead: predict next 24 hourly net-load values

HIST_FEATURES = ["net_load_mw", "pv_mw", "demand_mw", "ghi_wm2", "t_amb_c",
                  "clearness_index", "bess_soc_mwh"]

def add_calendar_features(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df

CAL_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]

def build_sequence_windows(df):
    """Build (X_hist, X_future_cal, y) arrays: one sample per day, forecast
    made at end of day D (hour 23) for all 24 hours of day D+1."""
    df = add_calendar_features(df)
    hist_arr = df[HIST_FEATURES].values.astype(np.float32)
    cal_arr = df[CAL_FEATURES].values.astype(np.float32)
    target_arr = df["net_load_mw"].values.astype(np.float32)

    n = len(df)
    n_days = n // 24
    X_hist, X_fcal, Y, day_start_idx = [], [], [], []
    for d in range(7, n_days - 1):  # need >=1 week history, and a following day to predict
        end_hist = (d + 1) * 24         # end of day d (exclusive)
        start_hist = end_hist - LOOKBACK
        start_tgt = end_hist
        end_tgt = end_hist + HORIZON
        if start_hist < 0 or end_tgt > n:
            continue
        X_hist.append(hist_arr[start_hist:end_hist])
        X_fcal.append(cal_arr[start_tgt:end_tgt])
        Y.append(target_arr[start_tgt:end_tgt])
        day_start_idx.append(start_tgt)
    return (np.stack(X_hist), np.stack(X_fcal), np.stack(Y), np.array(day_start_idx))

def chronological_split(n_samples, train_frac=0.70, val_frac=0.15):
    n_train = int(n_samples * train_frac)
    n_val = int(n_samples * val_frac)
    idx_train = np.arange(0, n_train)
    idx_val = np.arange(n_train, n_train + n_val)
    idx_test = np.arange(n_train + n_val, n_samples)
    return idx_train, idx_val, idx_test

def build_tabular_features(df):
    """Feature-engineered tabular dataset for XGBoost: one row per forecast day,
    24 target columns (net_load_mw for hour 0..23 of the next day)."""
    df = add_calendar_features(df)
    n = len(df)
    n_days = n // 24
    rows = []
    targets = []
    net_load = df["net_load_mw"].values
    pv = df["pv_mw"].values
    demand = df["demand_mw"].values
    soc = df["bess_soc_mwh"].values
    clr = df["clearness_index"].values

    for d in range(7, n_days - 1):
        end_hist = (d + 1) * 24
        start_tgt = end_hist
        end_tgt = end_hist + HORIZON
        if end_hist - 168 < 0 or end_tgt > n:
            continue
        last24 = net_load[end_hist-24:end_hist]
        last168 = net_load[end_hist-168:end_hist]
        same_hour_yday = net_load[end_hist-24:end_hist]          # yesterday's 24h profile
        same_hour_lastweek = net_load[end_hist-168:end_hist-144]  # same day last week
        feat = {
            "last24_mean": last24.mean(), "last24_std": last24.std(),
            "last24_min": last24.min(), "last24_max": last24.max(),
            "last168_mean": last168.mean(), "last168_std": last168.std(),
            "pv_last24_mean": pv[end_hist-24:end_hist].mean(),
            "demand_last24_mean": demand[end_hist-24:end_hist].mean(),
            "soc_now": soc[end_hist-1],
            "clearness_last24_mean": clr[end_hist-24:end_hist].mean(),
            "month": df["month"].values[end_hist-1],
            "dow_next": df["dow"].values[start_tgt],
            "is_weekend_next": df["is_weekend"].values[start_tgt],
        }
        for h in range(24):
            feat[f"yday_h{h}"] = same_hour_yday[h]
            feat[f"lastweek_h{h}"] = same_hour_lastweek[h]
        rows.append(feat)
        targets.append(net_load[start_tgt:end_tgt])
    X = pd.DataFrame(rows)
    Y = np.stack(targets)
    return X, Y
