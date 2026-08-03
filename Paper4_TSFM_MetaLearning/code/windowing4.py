"""
Windowing for zero-/few-shot load forecasting. Each sample is a single
grid's 168-hour lookback window plus 24-hour known-future calendar
covariates, predicting that grid's next 24 hours of load. The source
corpus produces many such samples across 16 grids; the Ghana target
produces samples from one grid only.
"""
import numpy as np
import pandas as pd

LOOKBACK = 168
HORIZON = 24
HIST_FEATURES = ["load_mw", "t_amb_c"]
CAL_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]


def add_calendar_features(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def build_windows_single_grid(df, peak_mw):
    """df: one grid's hourly data (already sorted by timestamp). Returns
    normalized (by that grid's own peak_mw) history, future-calendar, and
    target arrays."""
    df = add_calendar_features(df).reset_index(drop=True)
    n = len(df)
    hist_arr = df[HIST_FEATURES].values.astype(np.float32)
    hist_arr[:, 0] = hist_arr[:, 0] / peak_mw  # normalize load by this grid's own peak
    hist_arr[:, 1] = hist_arr[:, 1] / 40.0     # rough temperature scale
    cal_arr = df[CAL_FEATURES].values.astype(np.float32)
    y_arr = (df["load_mw"].values / peak_mw).astype(np.float32)

    n_days = n // 24
    day_starts = np.arange(0, n_days * 24, 24)
    Xh, Xf, Y = [], [], []
    for d in day_starts:
        h0 = d - LOOKBACK
        f1 = d + HORIZON
        if h0 < 0 or f1 > n:
            continue
        Xh.append(hist_arr[h0:d])
        Xf.append(cal_arr[d:f1])
        Y.append(y_arr[d:f1])
    if len(Xh) == 0:
        return None
    return np.stack(Xh), np.stack(Xf), np.stack(Y)


def build_source_dataset(source_df):
    """Builds pooled (grid-labeled) windows across all source grids."""
    all_Xh, all_Xf, all_Y, all_gid = [], [], [], []
    for gid, g in source_df.groupby("grid_id"):
        g = g.sort_values("timestamp")
        peak_mw = g["peak_mw"].iloc[0]
        res = build_windows_single_grid(g, peak_mw)
        if res is None:
            continue
        Xh, Xf, Y = res
        all_Xh.append(Xh); all_Xf.append(Xf); all_Y.append(Y)
        all_gid.append(np.full(len(Xh), gid))
    return (np.concatenate(all_Xh), np.concatenate(all_Xf), np.concatenate(all_Y),
            np.concatenate(all_gid))


def build_target_dataset(target_df, peak_mw):
    g = target_df.sort_values("timestamp")
    Xh, Xf, Y = build_windows_single_grid(g, peak_mw)
    return Xh, Xf, Y


def chronological_split(n_samples, train_frac=0.70, val_frac=0.15):
    n_train = int(n_samples * train_frac)
    n_val = int(n_samples * val_frac)
    idx_train = np.arange(0, n_train)
    idx_val = np.arange(n_train, n_train + n_val)
    idx_test = np.arange(n_train + n_val, n_samples)
    return idx_train, idx_val, idx_test


if __name__ == "__main__":
    source = pd.read_csv("source_corpus.csv", parse_dates=["timestamp"])
    target = pd.read_csv("ghana_target.csv", parse_dates=["timestamp"])
    Xh, Xf, Y, gid = build_source_dataset(source)
    print("Source windows:", Xh.shape, Xf.shape, Y.shape, "grids represented:", len(np.unique(gid)))
    Xht, Xft, Yt = build_target_dataset(target, peak_mw=3952.0)
    print("Target windows:", Xht.shape, Xft.shape, Yt.shape)
