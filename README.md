# SmartCharge AI — Intelligent EV Charging Load Prediction with Neural Networks

> A **Machine Learning Engineering** project that leverages deep neural networks and statistical baselines to predict **electric vehicle (EV) charging loads (kWh)** from real-world residential and traffic data.

---

## 🧠 Project Overview

**SmartCharge AI** is designed to predict how much electricity an electric vehicle will consume during each residential charging session.  
By combining **charging-behavior features** (start time, duration, weekday, user type) with **local traffic density**, the model learns non-linear relationships that drive real-world EV energy demand.

As a **machine learning engineer**, this project demonstrates:
- Building a preprocessing pipeline for mixed temporal and tabular data.  
- Training and evaluating both classical (Linear Regression) and neural (PyTorch NN) models.  
- Managing artifacts (scalers, imputers, weights) for production-ready inference.  
- Designing a deployable API-friendly inference script for real-time prediction.

---

##  Business Impact

Predicting EV charging demand enables:
-  **Smart-grid load balancing** and power allocation.  
-  **Dynamic pricing and energy cost optimization.**  
-  **Infrastructure planning** — when and where to add chargers.  
-  **Sustainability forecasting** — aligning demand with renewable energy generation.

---

##  Dataset Summary

### 1 `charging_report.csv`
| Column | Description |
|--------|-------------|
| `session_ID` | Unique ID for each charging session |
| `Garage_ID`, `User_ID` | Identifiers for the charger and user |
| `User_type` | `"Private"` or `"Shared"` |
| `Start_plugin`, `End_plugout` | Timestamps for plug-in and plug-out |
| `El_kWh` | Target variable — total charged energy |
| `Duration_hours` | Charging duration |
| `Plugin_category` | Time-of-day category |
| `Duration_category` | Duration range (e.g., 3–6 hours) |

> Note: The dataset uses **European decimal notation** (commas as decimals).

---

### 2️ `local_traffic.csv`
Hourly vehicle counts from five nearby locations:

| Column | Description |
|--------|-------------|
| `Date_from` | Start of the one-hour traffic interval |
| `Date_to` | End of the interval |
| `Location 1` – `Location 5` | Vehicle counts per site |

---

##  Data Processing Pipeline

1. **Timestamp parsing & rounding** to hourly intervals.  
2. **Merging datasets** on `Start_plugin_hour ≈ Date_from`.  
3. **Dropping non-informative identifiers.**  
4. **Numeric normalization** (replace commas, handle missing values).  
5. **Feature scaling** with `StandardScaler`.  
6. **Median imputation** for sparse traffic records.  
7. **Artifact persistence** for model reproducibility.

---

## Model Architecture

###  Baseline: Linear Regression (scikit-learn)
A simple regression model trained to establish baseline performance.

###  Neural Network: PyTorch Sequential Model
```
Input  →  Linear(56) → ReLU
        →  Linear(28) → ReLU
        →  Linear(1)
```

**Loss Function:** Mean Squared Error (MSE)  
**Optimizer:** Adam (learning rate = 7e-4)  
**Epochs:** 2000 – 3000  

---

## Performance Metrics

| Model | Test MSE | Test RMSE (kWh) |
|-------|-----------|----------------|
| Linear Regression | ≈ 139.7 | ≈ 11.82 |
| Neural Network | ≈ 123.7 | ≈ 11.12 |

> The neural model achieves roughly **6% lower error**, capturing non-linear demand patterns.

---

## Repository Structure

```
SmartCharge-AI/
│
├── charging_report.csv
├── local_traffic.csv
│
├── train.py      # Full training pipeline
├── predict_one.py         # Single-session inference script
│
├── models/
│   ├── model.pth          # Trained neural net weights
│   ├── imputer.pkl        # Saved median imputer
│   ├── scaler.pkl         # Feature scaler
│   ├── feature_cols.npy   # Feature order for inference
│   └── model_config.json  # Architecture metadata
│
└── README.md
```

---

## Getting Started

### 1️ Clone the repo
```bash
git clone https://github.com/<your-username>/SmartCharge-AI.git
cd SmartCharge-AI
```

### 2️ Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# OR
.venv\Scripts\activate           # Windows
```

### 3️ Install dependencies
```bash
pip install -r requirements.txt
# or
pip install pandas numpy scikit-learn torch joblib
```

---

## Training

Run the full training pipeline:
```bash
python train_and_save.py
```

This script:
- Cleans and merges input datasets  
- Trains and evaluates both baselines  
- Saves artifacts and model weights under `/models`

---

## Predicting a New Charging Session

To predict energy usage for a new event:
```bash
python predict_one.py
```

Example usage in code:
```python
pred = predict_kwh(
    start_plugin_str="21.12.2018 10:20",
    duration_hours=0.05,
    traffic_hourly=prepare_traffic_hourly("local_traffic.csv"),
    art_dir="models"
)
print(f"Predicted energy: {pred:.3f} kWh")
```

Output:
```
Predicted energy: 0.342 kWh
```

---

## Technologies

- **Python 3.10+**  
- **Pandas**, **NumPy** — Data processing  
- **scikit-learn** — Feature scaling, baselines  
- **PyTorch** — Neural network architecture & training  
- **Joblib** — Model artifact storage  

---

## Engineering Highlights

- Fully reproducible preprocessing → scaler, imputer, and model stored together.  
- Modular inference design for integration into REST APIs or IoT gateways.  
- Tolerant time-series merge logic (±60 min window).  
- Handles numeric, temporal, and categorical inputs robustly.  

---

## Future Enhancements

- Temporal feature encoding (sin/cos for hour-of-day).  
- Lagged traffic signals to anticipate local congestion.  
- Gradient Boosting or Transformer-based architectures for comparison.  
- Dockerized API for **real-time energy prediction**.  

---

## Author

**Olumba Chidubem Patrick**  
Machine Learning Engineer | Software Developer  
[LinkedIn](https://www.linkedin.com/in/patrick-olumba) • [GitHub](https://github.com/patdal1810)

---

## License

Licensed under the **MIT License** — free for personal and commercial use with attribution.
