import os
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
import joblib


ART_DIR = "models"
TRAFFIC_CSV = "local_traffic.csv"


# Setting up utilities
def build_model_from_config(cfg: dict) -> nn.Sequential:
    """Build the exact model architecture from saved config."""
    layers = []
    in_f = cfg["in_features"]
    for h in cfg["hidden"]:
        layers.append(nn.Linear(in_f, h))
        layers.append(nn.ReLU())
        in_f = h
    layers.append(nn.Linear(in_f, cfg["out_features"]))
    return nn.Sequential(*layers)

def build_model_from_state_dict(state_dict: dict) -> nn.Sequential:
    """
    Rebuild model architecture directly from state_dict shapes.
    Useful if config is missing or weights come from a different net.
    """
    # Collect linear weight keys in order: '0.weight', '2.weight', ... and so on
    lin_keys = [k for k in state_dict.keys() if k.endswith(".weight")]
    lin_keys = sorted(lin_keys, key=lambda k: int(k.split('.')[0]))

    shapes = [state_dict[k].shape for k in lin_keys]  # (out_features, in_features)

    layers = []
    for i, (out_f, in_f) in enumerate(shapes):
        layers.append(nn.Linear(in_f, out_f))
        if i < len(shapes) - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)

def load_artifacts(art_dir=ART_DIR):
    """Load imputer, scaler, feature columns, config and state dict."""
    imputer = joblib.load(os.path.join(art_dir, "imputer.pkl"))
    scaler  = joblib.load(os.path.join(art_dir, "scaler.pkl"))
    feature_cols = np.load(os.path.join(art_dir, "feature_cols.npy"), allow_pickle=True).tolist()

    cfg_path = os.path.join(art_dir, "model_config.json")
    state_path = os.path.join(art_dir, "model.pth")

    cfg = None
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    state = torch.load(state_path, map_location="cpu")

    return imputer, scaler, feature_cols, cfg, state

def prepare_traffic_hourly(traffic_csv: str):
    """Recreate hourly traffic table exactly like training."""
    t = pd.read_csv(traffic_csv, sep=';', decimal=',', engine='python')
    t.columns = t.columns.str.strip()
    t["Date_from"] = pd.to_datetime(t["Date_from"], dayfirst=True, errors="coerce").dt.round("h")
    traffic_num = t.select_dtypes(include="number").columns
    if len(traffic_num) == 0:
        return t.drop_duplicates("Date_from")[["Date_from"]].copy()
    return t.groupby("Date_from", as_index=False)[traffic_num].mean()


# Making a single prediction
def predict_kwh(start_plugin_str: str,
                duration_hours: float,
                traffic_hourly: pd.DataFrame,
                art_dir=ART_DIR,
                asof_tolerance="60min") -> float:
    """
    start_plugin_str: e.g., "21.12.2018 10:20"
    duration_hours:   e.g., 0.05
    """
    imputer, scaler, feature_cols, cfg, state = load_artifacts(art_dir)

    # Build one-row charging dataframe with engineered time features
    plug_hour = pd.to_datetime(start_plugin_str, dayfirst=True, errors="coerce").round("h")
    one = pd.DataFrame({
        "Plug_hour": [plug_hour],
        "Duration_hours": [duration_hours],
    })
    # engineered time features making sure it matches training
    one["hour"] = one["Plug_hour"].dt.hour
    one["dow"]  = one["Plug_hour"].dt.dayofweek
    one["mon"]  = one["Plug_hour"].dt.month
    one["hour_sin"] = np.sin(2*np.pi*one["hour"]/24)
    one["hour_cos"] = np.cos(2*np.pi*one["hour"]/24)
    one["dow_sin"]  = np.sin(2*np.pi*one["dow"]/7)
    one["dow_cos"]  = np.cos(2*np.pi*one["dow"]/7)

    # Merging nearest traffic hour + or - as of tolerance
    one_sorted = one.sort_values("Plug_hour")
    th_sorted  = traffic_hourly.sort_values("Date_from")
    merged = pd.merge_asof(
        one_sorted, th_sorted,
        left_on="Plug_hour", right_on="Date_from",
        direction="nearest", tolerance=pd.Timedelta(asof_tolerance)
    )

    # Keeping numeric features and aligning to training feature order
    merged = merged.drop(columns=["Plug_hour","Date_from"], errors="ignore")
    num = merged.select_dtypes(include="number").copy()
    X_one = num.reindex(columns=feature_cols, fill_value=np.nan)

    # Inputing and Scaling
    X_imp = imputer.transform(X_one)
    X_s   = scaler.transform(X_imp)

    # Rebuilding model and loading weights
    if cfg is not None:
        model = build_model_from_config(cfg)
        # To be on a safe side, if feature count changed, rebuild from state_dict
        if model[0].in_features != X_s.shape[1]:
            model = build_model_from_state_dict(state)
    else:
        model = build_model_from_state_dict(state)

    model.load_state_dict(state, strict=False)  # strict=False tolerates minor key diffs
    model.eval()

    # Time to Predict...
    with torch.no_grad():
        x_tensor = torch.tensor(X_s, dtype=torch.float32)
        y_hat = model(x_tensor).cpu().numpy().ravel()[0]
    return float(y_hat)


# Usage in main
if __name__ == "__main__":
    # Prepare traffic hourly once
    traffic_hourly = prepare_traffic_hourly(TRAFFIC_CSV)

    # For example: plug at 21.12.2018 10:20 for ~0.05 hours
    pred = predict_kwh(
        start_plugin_str="21.12.2018 10:20",
        duration_hours=0.08,
        traffic_hourly=traffic_hourly,
        art_dir=ART_DIR,
        asof_tolerance="60min"
    )
    print(f"Predicted energy for this session: {pred:.3f} kWh")
