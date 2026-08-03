"""
Graph-structured windowing for the Niger agrivoltaic case study. Builds
day-ahead forecast samples across all 20 zones simultaneously, so that a
graph neural network can pass messages across zones at every timestep.
"""
import numpy as np
import pandas as pd

LOOKBACK = 168
HORIZON = 24
N_ZONES = 20

HIST_FEATURES = ["demand_mw", "irrigation_mw", "cooling_mw", "pv_mw", "ghi_wm2", "t_amb_c", "clearness_index"]
CAL_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]
TARGET = "demand_mw"


def add_calendar_features(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def build_graph_windows(df):
    df = add_calendar_features(df)
    pivot_hist = {f: df.pivot(index="timestamp", columns="zone", values=f) for f in HIST_FEATURES}
    pivot_cal = {f: df.pivot(index="timestamp", columns="zone", values=f) for f in CAL_FEATURES if f != "is_weekend"}
    pivot_cal["is_weekend"] = df.pivot(index="timestamp", columns="zone", values="is_weekend")
    timestamps = pivot_hist[HIST_FEATURES[0]].index

    n_total_hours = len(timestamps)
    n_days = n_total_hours // 24
    day_starts = np.arange(0, n_days * 24, 24)

    X_hist_all = np.stack([pivot_hist[f].values for f in HIST_FEATURES], axis=-1)  # (H, Z, F)
    cal_feature_order = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]
    X_cal_all = np.stack([pivot_cal[f].values for f in cal_feature_order], axis=-1)  # (H, Z, Fc)
    Y_all = pivot_hist[TARGET].values  # (H, Z)

    X_hist_samples, X_fut_samples, Y_samples = [], [], []
    for d_start in day_starts:
        hist_start = d_start - LOOKBACK
        fut_end = d_start + HORIZON
        if hist_start < 0 or fut_end > n_total_hours:
            continue
        X_hist_samples.append(X_hist_all[hist_start:d_start])           # (168, 20, 7)
        X_fut_samples.append(X_cal_all[d_start:fut_end])                # (24, 20, 7)
        Y_samples.append(Y_all[d_start:fut_end])                        # (24, 20)

    X_hist = np.stack(X_hist_samples).astype(np.float32)
    X_fut = np.stack(X_fut_samples).astype(np.float32)
    Y = np.stack(Y_samples).astype(np.float32)
    return X_hist, X_fut, Y, timestamps


def chronological_split(n_samples, train_frac=0.70, val_frac=0.15):
    n_train = int(n_samples * train_frac)
    n_val = int(n_samples * val_frac)
    idx_train = np.arange(0, n_train)
    idx_val = np.arange(n_train, n_train + n_val)
    idx_test = np.arange(n_train + n_val, n_samples)
    return idx_train, idx_val, idx_test


def build_edge_index(edge_df, n_zones=N_ZONES, bidirectional=True):
    src = edge_df["src"].values
    dst = edge_df["dst"].values
    if bidirectional:
        src2 = np.concatenate([src, dst])
        dst2 = np.concatenate([dst, src])
    else:
        src2, dst2 = src, dst
    self_idx = np.arange(n_zones)
    src2 = np.concatenate([src2, self_idx])
    dst2 = np.concatenate([dst2, self_idx])
    return np.stack([src2, dst2], axis=0)


def build_normalized_adjacency(edge_df, n_zones=N_ZONES):
    """Symmetric-normalized adjacency matrix D^-1/2 (A+I) D^-1/2, Kipf-Welling
    style, as a dense (Z, Z) matrix suitable for a single batched matmul."""
    A = np.eye(n_zones)
    for _, row in edge_df.iterrows():
        A[row["src"], row["dst"]] = 1.0
        A[row["dst"], row["src"]] = 1.0
    deg = A.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    return A_norm.astype(np.float32)


if __name__ == "__main__":
    df = pd.read_csv("niger_agrivoltaic_dataset.csv", parse_dates=["timestamp"])
    edge_df = pd.read_csv("niger_zone_graph_edges.csv")
    X_hist, X_fut, Y, timestamps = build_graph_windows(df)
    print("X_hist:", X_hist.shape, "X_fut:", X_fut.shape, "Y:", Y.shape)
    edge_index = build_edge_index(edge_df)
    print("edge_index:", edge_index.shape)
    idx_train, idx_val, idx_test = chronological_split(len(Y))
    print("train/val/test:", len(idx_train), len(idx_val), len(idx_test))
