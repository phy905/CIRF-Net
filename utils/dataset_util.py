import os
import asyncio
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import lightgbm as lgb
from utils.sys_util import print_and_save


def load_env_data(
    csv_path,
    seq_len=128,
    pred_steps=12,
    use_lgbm=True,
    top_k_features=6,
    target_col="air_humidity",
    cycle="daily",
    log_file="runs/env_data_loading.log",
    **kwargs,
):
    df = pd.read_csv(csv_path)

    df = df.sort_values("date")

    feature_cols_all = df.columns.to_list()

    df["date"] = pd.to_datetime(df["date"])
    df["minute"] = df["date"].dt.minute
    df["hour"] = df["date"].dt.hour + df["date"].dt.minute / 60.0
    df["day"] = df["date"].dt.day
    df["weekday"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month
    if cycle == "daily":
        cycle_index = df["hour"] / 24.0
    elif cycle == "weekly":
        cycle_index = (df["weekday"] * 24 + df["hour"]) / (7 * 24.0)
    elif cycle == "monthly":
        cycle_index = (df["day"] * 24 + df["hour"]) / (31 * 24.0)
    else:
        raise ValueError("cycle must be one of daily/weekly/monthly ")

    if use_lgbm:
        print_and_save("Perform feature selection using LightGBM", log_file=log_file, emoji_prefix="🌲")
        feature_candidates = (
            df[feature_cols_all].drop(columns=["date", target_col]).dropna()
        )

        # scaler = MinMaxScaler()
        # X = scaler.fit_transform(feature_candidates)
        # y = df[target_col].loc[feature_candidates.index].values
        X_temp = feature_candidates.values
        y_temp = df[target_col].loc[feature_candidates.index].values

        lgb_train = lgb.Dataset(X_temp, y_temp, free_raw_data=False)
        params = {
            "boosting_type": "gbdt",
            "objective": "regression",
            "metric": "mse",
            "num_leaves": 100,
            "learning_rate": 0.1,
            "verbose": -1,
        }
        model = lgb.train(params, lgb_train, num_boost_round=200)

        importance_df = pd.DataFrame(
            {
                "name": feature_candidates.columns,
                "feature_importance": model.feature_importance(importance_type="gain"),
            }
        ).sort_values("feature_importance", ascending=False)

        feature_cols = importance_df["name"].head(top_k_features).tolist()
        print_and_save(f"Top-{top_k_features} Selected Features: {feature_cols}", log_file=log_file, emoji_prefix="✅")
    else:
        feature_cols = [c for c in feature_cols_all if c != target_col]

    feature_cols = [target_col] + feature_cols

    X_raw = df[feature_cols].values
    y_raw = df[target_col].values

    X_seq, y_seq = [], []
    x_mark_seq, y_mark_seq = [], []
    y_raw_sliding = []
    
    time_features = np.stack(
        [
            np.array(df["minute"].values) / 60.0,
            np.array(df["hour"].values) / 24.0,
            np.array(df["day"].values) / 31.0,
            np.array(df["weekday"].values) / 7.0,
            np.array(df["month"].values) / 12.0,
        ],
        axis=1,
    )  # shape = (N, 5)
    
    hour_val = np.array(df["hour"].values)
    weekday_val = np.array(df["weekday"].values)
    month_val = np.array(df["month"].values)

    for i in range(len(X_raw) - seq_len - pred_steps):
        X_seq.append(X_raw[i : i + seq_len])
        y_seq.append(y_raw[i + seq_len : i + seq_len + pred_steps])
        x_mark_seq.append(time_features[i : i + seq_len])
        y_mark_seq.append(time_features[i + seq_len : i + seq_len + pred_steps])
        y_raw_sliding.append(y_raw[i : i + seq_len])

    X_seq = np.array(X_seq)  # (N, seq_len, features)
    y_seq = np.array(y_seq)  # (N, pred_steps)
    x_mark_seq = np.array(x_mark_seq)  # (N, seq_len, time_features)
    y_mark_seq = np.array(y_mark_seq)  # (N, pred_steps, time_features)
    y_raw_sliding = np.array(y_raw_sliding)

    X_seq = np.transpose(X_seq, (0, 2, 1))  # (N, features, seq_len)

    return (
        X_seq,
        y_seq,
        x_mark_seq,
        y_mark_seq,
        feature_cols,
        target_col,
        None,
        None,
        y_raw,
        y_raw_sliding,
        cycle_index.values,
    )


def load_weather_data(
    csv_path,
    seq_len=128,
    pred_steps=12,
    target_col="temp_C",
    drop_cols=("id", "date_id"),
    encode_weather=True,
    cycle="daily",
    log_file="runs/weather_data_loading.log",
    **kwargs,
):

    df = pd.read_csv(csv_path)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["minute"] = df["date"].dt.minute
    df["hour"] = df["date"].dt.hour
    df["day"] = df["date"].dt.day
    df["weekday"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month

    time_features = np.stack(
        [
            df["minute"].values / 60.0,
            df["hour"].values / 24.0,
            df["day"].values / 31.0,
            df["weekday"].values / 7.0,
            df["month"].values / 12.0,
        ],
        axis=1,
    )

    # --- cycle_index ---
    if cycle == "daily":
        cycle_index = df["hour"].values / 24.0
    elif cycle == "weekly":
        cycle_index = (df["weekday"].values * 24 + df["hour"].values) / (7 * 24)
    elif cycle == "monthly":
        cycle_index = (df["day"].values * 24 + df["hour"].values) / (31 * 24)
    else:
        raise ValueError("cycle must be daily / weekly / monthly")

    if encode_weather and "weather_type" in df.columns:
        weather_dummies = pd.get_dummies(df["weather_type"], prefix="weather")
        df = pd.concat([df.drop(columns=["weather_type"]), weather_dummies], axis=1)

    drop_cols = set(drop_cols)
    drop_cols.add("date")
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                print_and_save(f"Converted column '{col}' to numeric", log_file=log_file)
            except:
                print_and_save(f"Warning: Dropping non-numeric column '{col}'", log_file=log_file)
                df = df.drop(columns=[col])
    
    if df.isnull().any().any():
        print_and_save(f"Found missing values, filling with 0", log_file=log_file)
        df = df.fillna(0)

    feature_cols = [target_col] + [c for c in df.columns if c != target_col]
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)

    X_seq, y_seq = [], []
    x_mark, y_mark = [], []
    y_raw_sliding = []

    for i in range(len(X) - seq_len - pred_steps):
        X_seq.append(X[i : i + seq_len])
        y_seq.append(y[i + seq_len : i + seq_len + pred_steps])

        x_mark.append(time_features[i : i + seq_len])
        y_mark.append(time_features[i + seq_len : i + seq_len + pred_steps])

        y_raw_sliding.append(y[i : i + seq_len])

    X_seq = np.array(X_seq)  # (N, seq_len, features)
    y_seq = np.array(y_seq)  # (N, pred_steps)
    x_mark = np.array(x_mark)  # (N, seq_len, 5)
    y_mark = np.array(y_mark)  # (N, pred_steps, 5)
    y_raw_sliding = np.array(y_raw_sliding)

    X_seq = np.transpose(X_seq, (0, 2, 1))

    y_raw = y

    print_and_save(
        f"Weather dataset loaded: {X_seq.shape[0]} samples, {X_seq.shape[1]} features",
        log_file=log_file,
        emoji_prefix="✅"
    )

    return (
        X_seq,
        y_seq,
        x_mark,
        y_mark,
        feature_cols,
        target_col,
        None,
        None,
        y_raw,
        y_raw_sliding,
        cycle_index[: len(X_seq)],
    )


def load_data(data_source="env", **kwargs):
    data_source = data_source.lower()
    if data_source == "env":
        return load_env_data(**kwargs)
    elif data_source == "weather":
        return load_weather_data(**kwargs)
    else:
        raise ValueError(f"Unknown data source: {data_source}")


class EnvDataset(Dataset):
    def __init__(self, X, y, X_mark, y_mark, y_raw_sliding=None, cycle_index=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.X_mark = torch.tensor(X_mark, dtype=torch.float32)
        self.y_mark = torch.tensor(y_mark, dtype=torch.float32)
        self.y_raw_sliding = torch.tensor(y_raw_sliding, dtype=torch.float32)
        self.cycle_index = (torch.tensor(cycle_index, dtype=torch.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            self.X[idx], 
            self.y[idx],
            self.X_mark[idx], 
            self.y_mark[idx], 
            self.y_raw_sliding[idx],
            self.cycle_index[idx]
        )
