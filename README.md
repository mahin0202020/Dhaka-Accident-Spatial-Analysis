<div align="center">

# Dhaka Spatio-Temporal Road Accident Hotspot & Risk System

### Spatial Hotspot Detection (DBSCAN) & 4-Class Future Risk Forecasting (Keras ANN) for Dhaka

Identify high-density road accident corridors across Dhaka at a 500m × 500m grid resolution, forecast next-month accident risk levels using a spatio-temporal Artificial Neural Network, and explore historical and predicted risk zones in one interactive dark-mode dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![PyDeck](https://img.shields.io/badge/PyDeck-Geospatial-00A8E8?logo=mapbox&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?logo=pandas&logoColor=white)

</div>

---

## Table of Contents

1. [About the Project](#about-the-project)
2. [Screenshots](#screenshots)
3. [Key Features](#key-features)
4. [How It Works](#how-it-works)
5. [Tech Stack](#tech-stack)
6. [System & ML Architecture](#system--ml-architecture)
7. [Dataset & Feature Engineering](#dataset--feature-engineering)
8. [Model Architecture & Performance](#model-architecture--performance)
9. [Project Structure](#project-structure)
10. [Getting Started](#getting-started)
11. [Dashboard Modules](#dashboard-modules)
12. [Troubleshooting](#troubleshooting)
13. [Roadmap](#roadmap)
14. [Team](#team)
15. [Contributing](#contributing)
16. [License](#license)

---

## About the Project

Dhaka experiences severe traffic congestion and frequent road accidents across major arterial corridors, intersections, and mixed-traffic zones. Traditional accident reporting is reactive—highlighting where crashes occurred only after the fact—without providing spatial clustering of persistent danger zones or forward-looking risk forecasts for traffic planners.

The **Dhaka Spatio-Temporal Road Accident Hotspot & Risk System** bridges this gap by combining unsupervised spatial clustering with supervised deep learning:

- **Spatial Hotspot Detection (DBSCAN):** Clusters point-level accident coordinates across Dhaka to separate persistent accident blackspots (`483` distinct clusters) from isolated noise points.
- **Spatio-Temporal Risk Forecasting (Keras ANN):** Aggregates Dhaka into `1,656` uniform **500m × 500m** grid cells and trains a 4-class Artificial Neural Network (`Low`, `Moderate`, `High`, `Very High`) using historical accident lags, environmental conditions, road characteristics, cyclical month encodings, and DBSCAN hotspot features.
- **Interactive Decision Dashboard (Streamlit + PyDeck + Plotly):** Provides a unified two-tab dark-mode web application for exploring historical accident density and inspecting next-month risk predictions.

### Problems It Solves

| Problem | System Solution |
|---|---|
| Raw accident coordinates are too noisy to pinpoint persistent blackspots | DBSCAN spatial clustering isolates `483` high-density hotspot clusters from background noise |
| Reactive reporting fails to anticipate next-month risk surges | Spatio-temporal Keras ANN forecasts 4-class risk levels using lagged history and seasonality |
| Difficult to compare risk across neighborhoods uniformly | Standardizes Dhaka into `1,656` equal **500m × 500m** grid cells (`0.0045°` lat × `0.0049°` lon) |
| Static notebook charts are hard for non-technical stakeholders to explore | Interactive Streamlit + PyDeck dashboard with hover tooltips, filters, and Top-15 risk rankings |

---

## Screenshots


| Historical Hotspots & Density (Tab 1) | Future Risk Prediction Map (Tab 2) |
|---|---|
| ![Historical Tab](https://github.com/user-attachments/assets/3e933e2d-7ecf-43eb-856d-becc526b1cab) | ![Predictions Tab](https://github.com/user-attachments/assets/d33d6800-7c99-4c30-9d9a-a7b4158c0681) |

| ANN Training vs. Validation Loss | Month 12 Confusion Matrix |
|---|---|
| ![Loss Curve](https://github.com/user-attachments/assets/a53ca2a1-2157-4736-b085-4688fe816f09) | ![Confusion Matrix](https://github.com/user-attachments/assets/e5c2f199-72c9-4619-901e-ae703cfd25c3) |

---

## Key Features

### Tab 1: Historical Hotspots & Density (DBSCAN)

| Module | What You Can Do |
|---|---|
| **Interactive Filtering** | Filter `29,998` accident records by month(s) and accident severity (`Minor`, `Major`) |
| **Dual Geospatial Layers** | Toggle between **DBSCAN Hotspots** (`ScatterplotLayer` with cluster tooltips) and **Density Heatmap** (`HeatmapLayer` with tuned zoom-out threshold) |
| **Real-Time KPI Cards** | Track Total Accidents, Detected Hotspots (`483`), Hotspot Points, and Noise Ratio dynamically |
| **Environmental Breakdown** | Compare Minor vs. Major accidents across Weather Conditions and Time of Day (`Morning`, `Afternoon`, `Evening`, `Night`) |

### Tab 2: Future Risk Prediction (4-Class Keras ANN)

| Module | What You Can Do |
|---|---|
| **500m × 500m Risk Grid Map** | Inspect color-coded grid polygons (`Low` Green, `Moderate` Yellow, `High` Orange, `Very High` Red) with rich hover tooltips |
| **Controls & Threshold Filters** | Filter by evaluation month (`10`, `11`, `12`), risk categories, and minimum accident count slider |
| **Top 15 Highest-Risk Forecast** | View the top 15 most dangerous grid cells ranked by combined `High` / `Very High` probability with visual progress bars |
| **Trend & Distribution Analytics** | Compare Actual vs. Predicted risk distributions alongside the 12-month Dhaka accident seasonality curve |

---

## How It Works

```mermaid
flowchart LR
    A[Raw Dhaka Accident Data] --> B[DBSCAN Spatial Clustering]
    A --> C[500m × 500m Grid Aggregation]
    B --> D[Grid Hotspot Features]
    C --> E[Lag & Cyclical Feature Engineering]
    D --> E
    E --> F[Chronological Split & Scaling]
    F --> G[Keras ANN 64-32-4 Training]
    G --> H[4-Class Risk Predictions CSV]
    B --> I[Streamlit Dashboard Tab 1]
    H --> J[Streamlit Dashboard Tab 2]
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Deep Learning** | TensorFlow / Keras (`Sequential` ANN with Dropout & EarlyStopping) |
| **Machine Learning & Clustering** | Scikit-learn (`StandardScaler`, `DBSCAN`, evaluation metrics) |
| **Data Processing** | Pandas, NumPy |
| **Geospatial Visualization** | PyDeck (`PolygonLayer`, `ScatterplotLayer`, `HeatmapLayer`), Carto Basemaps |
| **Charts & Analytics** | Plotly Express, Matplotlib, Seaborn |
| **Web Dashboard** | Streamlit (Custom dark theme via `.streamlit/config.toml`) |

---

## System & ML Architecture

```mermaid
flowchart TD
    subgraph Data["Data Layer (data/)"]
        GM["dhaka_grid_month_updated.csv (1,656 cells × 12 months)"]
        DP["dbscan_points.csv (29,998 clustered points)"]
        GH["grid_hotspots.csv (Per-grid DBSCAN metrics)"]
    end

    subgraph Pipeline["Modeling Pipeline (02_ann_modeling.ipynb)"]
        FE["Spatio-Temporal Features (lag_1..3, rolling_mean_3m, sin/cos month)"]
        SP["Chronological Split (Train: M4–9 | Val: M10–11 | Test: M12)"]
        ANN["Keras ANN (Input -> Dense 64 -> Dropout -> Dense 32 -> Dropout -> Softmax 4)"]
        FE --> SP --> ANN
    end

    subgraph Dashboard["Streamlit App (app.py)"]
        T1["tab_historical.py (DBSCAN Map, Heatmap & EDA)"]
        T2["tab_predictions.py (500m Grid Map, Top 15 & Trends)"]
    end

    GM --> FE
    GH --> FE
    DP --> T1
    ANN -- "final_risk_predictions.csv" --> T2
```

### Key Design Decisions

- **Strict Chronological Splitting:** No random shuffling is used across time; Training (`Months 4–9`), Validation (`Months 10–11`), and Testing (`Month 12`) preserve temporal order to prevent future data leakage.
- **Leakage-Free Preprocessing:** Risk thresholds (`q25`, `q50`, `q75`), `StandardScaler` statistics, and lagged dynamic features (`t-1`) are computed strictly without peeking into the target month.
- **No Paid Map API Keys Required:** Uses Carto's free vector basemaps (`voyager-gl-style` / `dark-matter-gl-style`) inside PyDeck for crisp, zero-configuration rendering.

---

## Dataset & Feature Engineering

### Spatial Resolution
At Dhaka's mean latitude (`23.7993° N`), each grid cell spans:
- **North–South:** `0.0045°` latitude ($\approx 501\text{ m}$)
- **East–West:** `0.0049°` longitude ($\approx 499\text{ m}$)

### Engineered Features
- **Historical Lags:** `lag_1`, `lag_2`, `lag_3`, `rolling_mean_3m`, and `major_lag_1`
- **Lagged Environmental Conditions (`t-1`):** `avg_speed_lag1`, `avg_traffic_lag1`, `avg_visibility_lag1`, `night_ratio_lag1`, `bad_weather_ratio_lag1`, `bad_surface_ratio_lag1`
- **Cyclical Time Encoding:** `month_sin` and `month_cos`
- **Static Spatial & Road Features:** `lat_center`, `lon_center`, `avg_speed_limit`, road type ratios (`road_motorway`, `road_primary`, `road_secondary`, `road_residential`)
- **DBSCAN Hotspot Features:** `hotspot_points`, `hotspot_ratio`, `unique_clusters`

---

## Model Architecture & Performance

### Keras ANN Architecture
- **Input Layer:** Standardized spatio-temporal feature vector
- **Hidden Layer 1:** `Dense(64, activation="relu")` + `Dropout(0.25)`
- **Hidden Layer 2:** `Dense(32, activation="relu")` + `Dropout(0.20)`
- **Output Layer:** `Dense(4, activation="softmax")` (`Low`, `Moderate`, `High`, `Very High`)
- **Optimization:** `Adam(lr=0.001)`, `sparse_categorical_crossentropy`, `EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)`

### Baseline Evaluation Results (Month 12 Test Set — 1,656 Grid Cells)

| Metric | Score |
|---|---|
| **Test Accuracy** | `83.57%` (`0.8357`) |
| **Macro F1-Score** | `0.7749` |
| **Macro ROC-AUC** | `0.9991` |
| **Very High Risk Recall** | `100.0%` (`16 / 16` caught) |

> **Error Analysis:** Every misclassification on the Month 12 test set is off by at most **1 adjacent risk class** (zero catastrophic errors between `Low` and `High`/`Very High`).

---

## Project Structure

```text
DS424_project_Dhaka Traffic Accident/
├── .streamlit/
│   └── config.toml                    # Custom dark-mode theme configuration
├── data/
│   ├── dhaka_grid_month_updated.csv   # Main 500m × 500m monthly grid dataset
│   ├── dbscan_points.csv              # Point-level DBSCAN clustered accidents
│   ├── grid_hotspots.csv              # Aggregated per-grid DBSCAN features
│   ├── baseline_risk_predictions.csv  # Baseline ANN predictions (Months 10–12)
│   └── final_risk_predictions.csv     # Final ANN predictions (Months 10–12)
├── outputs/
│   ├── baseline_ann_loss_curve.png    # Training vs. validation loss plot
│   ├── baseline_ann_confusion_matrix.png
│   ├── baseline_risk_ann.keras        # Saved baseline Keras model
│   └── final_risk_ann.keras           # Saved final Keras model
├── 02_ann_modeling.ipynb              # End-to-end feature engineering & ANN notebook
├── app.py                             # Main Streamlit dashboard entry point
├── tab_historical.py                  # Tab 1: DBSCAN Hotspots & Density Heatmap
├── tab_predictions.py                 # Tab 2: 4-Class Future Risk Forecast
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python 3.10 or newer**
- **pip** and **Jupyter Notebook / VS Code**

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd "DS424_project_Dhaka Traffic Accident"
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn streamlit pydeck plotly
```

### 3. (Optional) Re-run the ANN Modeling Pipeline

Open `02_ann_modeling.ipynb` in VS Code or Jupyter and run all cells to retrain the Keras ANN, regenerate evaluation plots in `outputs/`, and export `data/final_risk_predictions.csv`.

### 4. Launch the Interactive Dashboard

```bash
streamlit run app.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## Dashboard Modules

| File | Responsibility |
|---|---|
| `app.py` | Page configuration, dark card CSS styling, and two-tab navigation wrapper |
| `tab_historical.py` | Loads `dbscan_points.csv`, renders DBSCAN hotspot scatter & density heatmap layers, KPI cards, and weather/time-of-day charts |
| `tab_predictions.py` | Loads `final_risk_predictions.csv` (with automatic fallback to `baseline_risk_predictions.csv`), renders 500m × 500m risk polygons, Top 15 forecast table, and monthly trend charts |
| `.streamlit/config.toml` | Enforces dark background (`#0b0f17`), card surface (`#131926`), and red accent (`#ef4444`) |

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `FileNotFoundError` for CSV files | Running `streamlit run` from outside the project root | `cd` into `DS424_project_Dhaka Traffic Accident` before running `streamlit run app.py` |
| Map street labels are dim or hard to read | Dark basemap text contrast | Switch `map_style` to Carto's `voyager-gl-style` or `positron-gl-style` |
| Heatmap saturates when zoomed out | `radiusPixels` too large for 30,000 points | Keep `radiusPixels=14` and `threshold=0.30` in `tab_historical.py` |
| `100%` test accuracy during retraining | Target column `risk_class` leaked into `feature_cols` | Ensure `"risk_class"` is in `exclude_cols` and keep the `assert` check in Cell 3 |

---

## Roadmap

Completed:

- [x] Dhaka 500m × 500m spatio-temporal grid aggregation (`1,656` cells × `12` months)
- [x] Point-level DBSCAN spatial clustering (`483` hotspot clusters)
- [x] Leakage-free spatio-temporal Keras ANN (`64 → 32 → 4`) with `0.9991` Macro ROC-AUC
- [x] Interactive two-tab dark-mode Streamlit + PyDeck + Plotly dashboard

Planned:

- [ ] Multi-year historical data integration to improve winter-to-monsoon seasonal transitions
- [ ] Live traffic & weather API ingestion for real-time weekly risk forecasting
- [ ] Comparative benchmarking against Spatio-Temporal Graph Neural Networks (ST-GNN) and XGBoost
- [ ] Cloud deployment on Streamlit Community Cloud

---

## Team

| Name | Role |
|---|---|
| **Abdur Rahman Hridoy** | Spatio-Temporal ANN Modeling, Feature Engineering & Dashboard Development |
| **Sheikh Mohammad Abdullah** | Spatial Clustering (DBSCAN), Data Engineering & Dashboard Integration |

Both members collaborated across data preparation, modeling, evaluation, visualization, and documentation.

---

## Contributing

1. Fork the repository and create a branch: `git checkout -b feature/your-feature`
2. Make your changes and verify the dashboard runs cleanly via `streamlit run app.py`
3. Commit with a clear message: `git commit -m "Add: short description"`
4. Push and open a Pull Request

---

## License

This project was developed for academic purposes (DS424). Add a license of your choice (for example MIT) before reusing it publicly.

---

<div align="center">

**Dhaka Spatio-Temporal Road Accident Hotspot & Risk System** · Built by Abdur Rahman Hridoy and Sheikh Mohammad Abdullah · Dhaka, Bangladesh

</div>
