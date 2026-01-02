import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW_SIZE = 30
SAMPLE_ROWS = 500 
DATASETS = ["FD001", "FD002", "FD003", "FD004"]
COLUMN_NAMES = [
    "engine_id", "cycle",
    "os1", "os2", "os3",
    "sensor1", "sensor2", "sensor3", "sensor4", "sensor5",
    "sensor6", "sensor7", "sensor8", "sensor9", "sensor10",
    "sensor11", "sensor12", "sensor13", "sensor14", "sensor15",
    "sensor16", "sensor17", "sensor18", "sensor19", "sensor20", "sensor21"
]
def load_cmappss_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")
    return df
def assign_columns(df):
    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(f"Expected {len(COLUMN_NAMES)} columns but found {df.shape[1]} in {df.shape}")
    df.columns = COLUMN_NAMES
    return df

def compute_train_rul(df_train):
    # RUL = max_cycle - cycle
    max_cycle = df_train.groupby("engine_id")["cycle"].max().reset_index()
    max_cycle.columns = ["engine_id", "max_cycle"]
    df = df_train.merge(max_cycle, on="engine_id", how="left")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    df = df.drop(columns=["max_cycle"])
    return df

def compute_test_rul(df_test, rul_values):
    # rul_values is an array of RUL values for each engine (from RUL file)
    last_cycles = df_test.groupby("engine_id")["cycle"].max().reset_index()
    last_cycles.columns = ["engine_id", "last_cycle"]
    rul_df = pd.DataFrame({
        "engine_id": sorted(df_test["engine_id"].unique()),
        "rul_from_file": np.array(rul_values).reshape(-1)
    })
    merged = last_cycles.merge(rul_df, on="engine_id", how="left")
    merged["failure_cycle"] = merged["last_cycle"] + merged["rul_from_file"]
    df = df_test.merge(merged[["engine_id", "failure_cycle"]], on="engine_id", how="left")
    df["RUL"] = df["failure_cycle"] - df["cycle"]
    df = df.drop(columns=["failure_cycle"])
    return df

def scale_features(train_df, test_df, feature_cols, output_dir):
    scaler = MinMaxScaler()
    scaler.fit(train_df[feature_cols].values)

    train_scaled = train_df.copy()
    test_scaled = test_df.copy()

    train_scaled[feature_cols] = scaler.transform(train_df[feature_cols].values)
    test_scaled[feature_cols]  = scaler.transform(test_df[feature_cols].values)

    joblib.dump(scaler, os.path.join(output_dir, "minmax_scaler.joblib"))
    return scaler, train_scaled, test_scaled

def create_sequences(data_df, feature_cols, window=WINDOW_SIZE, target_col="RUL"):
    X_list, y_list = [], []
    engine_ids = sorted(data_df["engine_id"].unique())
    for eng in engine_ids:
        eng_df = data_df[data_df["engine_id"]==eng].reset_index(drop=True)
        n = eng_df.shape[0]
        if n < window:
            continue
        for start in range(0, n - window + 1):
            end = start + window
            seq = eng_df.loc[start:end-1, feature_cols].values
            target = eng_df.loc[end-1, target_col]
            X_list.append(seq)
            y_list.append(target)
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y

def process_dataset(fd_tag, base_dir=BASE_DIR, window=WINDOW_SIZE):
    print(f"\n--- Processing {fd_tag} ---")
    train_file = os.path.join(base_dir, f"train_{fd_tag}.txt")
    test_file  = os.path.join(base_dir, f"test_{fd_tag}.txt")
    rul_file   = os.path.join(base_dir, f"RUL_{fd_tag}.txt")
    output_dir = os.path.join(base_dir, f"preprocessed_{fd_tag}_output")
    os.makedirs(output_dir, exist_ok=True)
    try:
        df_train_raw = load_cmappss_file(train_file)
        df_test_raw  = load_cmappss_file(test_file)
    except FileNotFoundError as e:
        print(f"Skipping {fd_tag}: {e}")
        return
    if not os.path.exists(rul_file):
        print(f"Warning: RUL file not found for {fd_tag} ({rul_file}). Skipping {fd_tag}.")
        return
    df_rul_raw = pd.read_csv(rul_file, sep=r"\s+", header=None, engine="python")

    print("Raw shapes:", df_train_raw.shape, df_test_raw.shape, df_rul_raw.shape)

    # assign column names
    df_train = assign_columns(df_train_raw)
    df_test  = assign_columns(df_test_raw)
    # compute RULs
    df_train = compute_train_rul(df_train)
    df_test  = compute_test_rul(df_test, df_rul_raw[0].values)
    # define feature columns (exclude engine_id & cycle & RUL)
    feature_cols = [c for c in COLUMN_NAMES if c not in ("engine_id", "cycle")]
    # scale features (fit on train only)
    scaler, df_train_scaled, df_test_scaled = scale_features(df_train, df_test, feature_cols, output_dir)
    # create sequences
    X_train, y_train = create_sequences(df_train_scaled, feature_cols, window=window, target_col="RUL")
    X_test, y_test   = create_sequences(df_test_scaled, feature_cols, window=window, target_col="RUL")
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)
    combined = pd.concat([df_train, df_test], axis=0, ignore_index=True)
    combined.head(SAMPLE_ROWS).to_csv(os.path.join(output_dir, f"preprocessed_sample_{fd_tag}.csv"), index=False)
    print("Saved outputs to:", output_dir)
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)
    print("Saved scaler:", os.path.join(output_dir, "minmax_scaler.joblib"))
    # integrity checks
    if X_train.size and np.isnan(X_train).any():
        raise AssertionError("NaNs found in X_train")
    if X_test.size and np.isnan(X_test).any():
        raise AssertionError("NaNs found in X_test")
    print("Integrity checks passed (no NaNs in sequences).")

def main():
    for fd in DATASETS:
        process_dataset(fd, base_dir=BASE_DIR, window=WINDOW_SIZE)
    print("\nAll done.")
if __name__ == "__main__":
    main()
