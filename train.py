import os
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

import torch
from torch import nn, optim


# Defining important variable
CHARGING_CSV = "charging_report.csv"
TRAFFIC_CSV  = "local_traffic.csv"
ART_DIR      = "models"

os.makedirs(ART_DIR, exist_ok=True)

# Loading CSV Files
charging = pd.read_csv(CHARGING_CSV, sep=';', decimal=',', engine='python')
traffic  = pd.read_csv(TRAFFIC_CSV,  sep=';', decimal=',', engine='python')

charging.columns = charging.columns.str.strip()
traffic.columns  = traffic.columns.str.strip()

# Passing time + round to hour
charging["Plug_hour"] = pd.to_datetime(
    charging["Start_plugin"], dayfirst=True, errors="coerce"
).dt.round("h")

traffic["Date_from"] = pd.to_datetime(
    traffic["Date_from"], dayfirst=True, errors="coerce"
).dt.round("h")

# simple engineered time features (kept numeric)
charging["hour"] = charging["Plug_hour"].dt.hour
charging["dow"]  = charging["Plug_hour"].dt.dayofweek
charging["mon"]  = charging["Plug_hour"].dt.month
charging["hour_sin"] = np.sin(2*np.pi*charging["hour"]/24)
charging["hour_cos"] = np.cos(2*np.pi*charging["hour"]/24)
charging["dow_sin"]  = np.sin(2*np.pi*charging["dow"]/7)
charging["dow_cos"]  = np.cos(2*np.pi*charging["dow"]/7)

# Aggregrating traffic per hour
traffic_num = traffic.select_dtypes(include="number").columns
if len(traffic_num) == 0:
    traffic_hourly = traffic.drop_duplicates("Date_from")[["Date_from"]].copy()
else:
    traffic_hourly = traffic.groupby("Date_from", as_index=False)[traffic_num].mean()

# Matching left to hour
df = pd.merge(
    charging, traffic_hourly,
    left_on="Plug_hour", right_on="Date_from",
    how="left", validate="many_to_one"
)


# Taking out unneeded columns
drop_cols = [
    "session_ID","Garage_ID","User_ID","Shared_ID","User_type",
    "Plugin_category","Duration_category",
    "Start_plugin","Start_plugin_hour","End_plugout","End_plugout_hour",
    "Plug_hour","Date_from","Date_to","month_plugin","weekdays_plugin"
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

# Setting up target plus features
if "El_kWh" not in df.columns:
    raise KeyError("El_kWh not found")

# Keeping the numeric-only features (simple, robust)
num_df = df.select_dtypes(include="number").copy()
if "El_kWh" not in num_df.columns:
    raise ValueError("After numeric-only filter, 'El_kWh' missing. Check types.")

X = num_df.drop(columns=["El_kWh"])
y = num_df["El_kWh"]

# Training and Splitting
X_train_df, X_test_df, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=2
)

# Input and scaling using standard scaler
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train_df)
X_test_imp  = imputer.transform(X_test_df)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train_imp)
X_test_s  = scaler.transform(X_test_imp)

# Saving feature column order (AFTER numeric filter)
feature_cols = X.columns.to_list()
np.save(os.path.join(ART_DIR, "feature_cols.npy"), np.array(feature_cols, dtype=object))
import joblib
joblib.dump(imputer, os.path.join(ART_DIR, "imputer.pkl"))
joblib.dump(scaler,  os.path.join(ART_DIR, "scaler.pkl"))

# Linear regression for baseline
lin = LinearRegression().fit(X_train_s, y_train)
lin_pred = lin.predict(X_test_s)
lin_mse  = mean_squared_error(y_test, lin_pred)
print(f"Linear — Test MSE: {lin_mse:.6f} | RMSE: {lin_mse**0.5:.6f}")

# Creating the pytorch model
torch.manual_seed(42)
in_features = X_train_s.shape[1]

model = nn.Sequential(
    nn.Linear(in_features, 56), nn.ReLU(),
    nn.Linear(56, 28), nn.ReLU(),
    nn.Linear(28, 1)
)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=7e-4, weight_decay=1e-5)

# Saving a tiny model config so we can rebuild the net exactly
cfg = {"in_features": int(in_features), "hidden": [56, 28], "out_features": 1}
with open(os.path.join(ART_DIR, "model_config.json"), "w") as f:
    json.dump(cfg, f)

# Training....
train_X = torch.tensor(X_train_s, dtype=torch.float32)
test_X  = torch.tensor(X_test_s,  dtype=torch.float32)
train_y_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
test_y_t  = torch.tensor(y_test.values,  dtype=torch.float32).view(-1, 1)

num_epochs = 2000
best = float("inf")
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    pred = model(train_X)
    train_mse = criterion(pred, train_y_t)
    train_mse.backward()
    optimizer.step()

    if (epoch + 1) % 400 == 0:
        model.eval()
        with torch.no_grad():
            val_pred = model(test_X)
            val_mse = criterion(val_pred, test_y_t).item()
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"train MSE: {train_mse.item():.6f} | val MSE: {val_mse:.6f}")
        if val_mse < best - 1e-4:
            best = val_mse
            torch.save(model.state_dict(), os.path.join(ART_DIR, "model_best.pth"))

# Finally save (last epoch)
torch.save(model.state_dict(), os.path.join(ART_DIR, "model.pth"))
print("Done!!! -> models/model.pth (and model_best.pth)")
