# ⚡ Predicting Residential EV Charging Loads using Neural Networks

> A data science project using **PyTorch**, **Pandas**, and **scikit-learn** to predict electric vehicle (EV) charging loads (kWh) from real-world residential charging and local traffic data.

---

## 🧠 Project Overview

This project trains a **neural network regressor** to estimate the **energy consumed (El_kWh)** during each EV charging session, based on both **charging behavior** (plug-in time, duration, etc.) and **external traffic density** near charging locations.

The goal is to build a predictive model that helps:

- Estimate charging loads for **unseen sessions** (e.g., future bookings).  
- Support **grid demand forecasting** for residential charging stations.  
- Evaluate how **traffic flow** correlates with EV usage patterns.

---

## 🗂 Dataset Description

### 1️⃣ `charging_report.csv`
Each row represents one residential EV charging session:

| Column | Description |
|--------|-------------|
| `session_ID` | Unique identifier for each session |
| `Garage_ID`, `User_ID` | Garage and user identifiers |
| `User_type` | "Private" or "Shared" charger |
| `Start_plugin`, `End_plugout` | Start and end timestamps |
| `Start_plugin_hour`, `End_plugout_hour` | Rounded hours of session |
| `El_kWh` | Charged energy (target variable) |
| `Duration_hours` | Duration of charging session |
| `Plugin_category` | Categorized plug-in time (morning, evening, etc.) |
| `Duration_category` | Categorized duration |

> Note: Some numeric values use **European commas** for decimals (e.g., `"0,35"` → `0.35`).

---

### 2️⃣ `local_traffic.csv`
Hourly vehicle counts across 5 nearby traffic locations:

| Column | Description |
|--------|-------------|
| `Date_from` | Start time of hourly traffic interval |
| `Date_to` | End time of interval |
| `Location 1` … `Location 5` | Vehicle counts per location |

---

## 🧩 Model Workflow

### ⚙️ Preprocessing Steps
1. Parse timestamps and floor to nearest hour.  
2. Merge charging and traffic data on `Start_plugin_hour ≈ Date_from`.  
3. Drop unused or identifier columns.  
4. Convert all numeric columns, replacing commas with dots.  
5. Impute missing values using **median imputation**.  
6. Scale features with **StandardScaler**.

### 🧮 Models Trained
| Model | Library | Notes |
|--------|----------|-------|
| Linear Regression | scikit-learn | Baseline model |
| Neural Network | PyTorch | Two hidden layers (56 → 28 → 1) with ReLU |

---

## 🧠 Training Results

| Metric | Linear Regression | Neural Network |
|--------|--------------------|----------------|
| Test MSE | ~139.7 | ~123.7 |
| Test RMSE | ~11.82 kWh | ~11.12 kWh |

> ✅ The neural network achieved ~6% lower error than linear regression, capturing non-linear dependencies between time, duration, and traffic.

---

## 🧱 Repository Structure

```
EV-Charging-Prediction/
│
├── charging_report.csv
├── local_traffic.csv
│
├── train_and_save.py        # Training pipeline + saves all artifacts
├── predict_one.py           # Inference script for unseen data
│
├── models/
│   ├── model.pth            # Trained model weights
│   ├── model_best.pth       # Best checkpoint (lowest val MSE)
│   ├── imputer.pkl          # Saved median imputer
│   ├── scaler.pkl           # Saved standard scaler
│   ├── feature_cols.npy     # Feature column order
│   └── model_config.json    # Architecture details
│
└── README.md
```

---

## 🚀 How to Run Locally

### 1️⃣ Clone the repository
```bash
git clone https://github.com/<your-username>/EV-Charging-Prediction.git
cd EV-Charging-Prediction
```

### 2️⃣ Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate     # macOS/Linux
# OR
.venv\Scripts\activate      # Windows
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

> If you don’t have a `requirements.txt`, use:
> ```bash
> pip install pandas numpy scikit-learn torch joblib
> ```

---

## 🧪 Training the Model
```bash
python train_and_save.py
```

This script:
- Cleans and merges the datasets  
- Trains both Linear Regression and Neural Network models  
- Prints training/validation losses  
- Saves all preprocessing artifacts and model weights in `/models`

---

## 🔮 Predicting a New Session

Use the `predict_one.py` script to predict the expected **energy (kWh)** for a new plug-in event.

```bash
python predict_one.py
```

Example usage inside the script:
```python
pred = predict_kwh(
    start_plugin_str="21.12.2018 10:20",  # Plug-in timestamp
    duration_hours=0.05,                  # Duration in hours
    traffic_hourly=prepare_traffic_hourly("local_traffic.csv"),
    art_dir="models"
)
print(f"Predicted energy for this session: {pred:.3f} kWh")
```

Expected output:
```
Predicted energy for this session: 0.342 kWh
```

---

## 📊 Example Output (Training Log)

```
Linear — Test MSE: 139.712488 | RMSE: 11.820004
Epoch [400/2000] train MSE: 130.674774 | val MSE: 140.430466
Epoch [800/2000] train MSE: 122.423889 | val MSE: 132.877869
Epoch [1200/2000] train MSE: 112.439461 | val MSE: 123.599930
Epoch [1600/2000] train MSE: 105.623222 | val MSE: 121.520691
Epoch [2000/2000] train MSE: 101.806381 | val MSE: 123.664955
NN — Test MSE: 123.664955 | RMSE: 11.120475
```

---

## 🧰 Technologies Used

- **Python 3.10+**
- **Pandas** — Data handling and preprocessing  
- **NumPy** — Numerical operations  
- **scikit-learn** — Data splitting, scaling, regression models  
- **PyTorch** — Neural network training and inference  
- **Joblib** — Artifact persistence  
- **JSON / NumPy** — Config and feature storage  

---

## 📈 Future Improvements

- Add **time-of-day sin/cos encoding** for cyclical time awareness  
- Include **lagged traffic variables** (previous hour, next hour)  
- Experiment with **dropout** and **batch normalization**  
- Try **Gradient Boosting (XGBoost / LightGBM)** for comparison  
- Deploy as a **Flask or FastAPI API** for real-time inference  

---

## 🧑‍💻 Author

**Olumba Chidubem Patrick**  
📍 Machine Learning Engineer | Software Developer  
💼 [LinkedIn](https://www.linkedin.com/in/patrickolumba) • [GitHub](https://github.com/patdal1810)

---

## 📜 License

This project is licensed under the **MIT License** — feel free to use, modify, and share with credit.
