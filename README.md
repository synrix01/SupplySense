# SupplySense — Logistics Cost & Delivery Intelligence

> **"Intelligent Logistics. Smarter Decisions."**

SupplySense is a lightweight, portfolio-ready Machine Learning web application that predicts **order shipping cost (BRL)** and **delivery duration (days & hours)** using two independent **Scikit-learn Multiple Linear Regression** pipelines, paired with an interactive **Streamlit + Plotly** analytics dashboard.

---

## Problem Statement

E-commerce sellers and operations teams need quick, interpretable estimates of fulfillment cost and transit duration *before* dispatching an order. Black-box models often obscure why a shipment is expensive or slow. SupplySense demonstrates how clean data preprocessing, geographic feature engineering, leakage-free validation, and transparent linear regression can deliver actionable logistics intelligence.

## Project Objectives

1. Build a reusable, memory-safe preprocessing pipeline supporting the **Olist Brazilian E-Commerce Public Dataset**.
2. Compute approximate seller-to-customer geographic distances via the **Haversine formula** without exploding memory on the geolocation table.
3. Train and evaluate two independent **Multiple Linear Regression** (`sklearn.linear_model.LinearRegression`) models with zero target leakage.
4. Explain individual predictions using exact additive linear feature contributions.
5. Present insights and live estimators in a polished SaaS-style Streamlit dashboard.

---

## Dataset Source & Attribution

SupplySense is built for the **Olist Brazilian E-Commerce Public Dataset** (historical Brazilian e-commerce orders from 2016–2018):

- **Source:** [Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Author / Provider:** Olist
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**)

Required CSV files inside `data/raw/`:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_geolocation_dataset.csv`
- *(Optional)* `product_category_name_translation.csv` (auto-translates Portuguese categories to English when present)

> **Important Honesty Notice:** Real data is **never** silently replaced. Because the Kaggle CSVs are not checked into this repository, SupplySense includes a clearly separated synthetic development dataset generator (`data/demo/`). When trained on demo data, the dashboard displays an unmistakable **`DEMO / SYNTHETIC DATA`** badge and top banner. Place the real CSVs in `data/raw/` and re-run `python src/train_models.py` to switch cleanly to real Olist data.

---

## Technology Stack

- **Language:** Python 3.10+
- **Data & Math:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `LinearRegression`)
- **Visualization:** Plotly (interactive dashboard charts), Matplotlib (notebook EDA)
- **Web App:** Streamlit
- **Persistence:** Joblib

---

## System Architecture

```mermaid
flowchart LR
    A["Olist CSVs (data/raw/) or\nDemo CSVs (data/demo/)"] --> B["src/data_loader.py"]
    B --> C["src/feature_engineering.py\n(ZIP Median Geo + Haversine)"]
    C --> D["src/preprocessing.py\n(Merging, Cleaning, Leakage Checks)"]
    D --> E["src/train_models.py\n(Sklearn Pipelines)"]
    E --> F["models/cost_model.pkl\nmodels/delivery_model.pkl\nmetadata.json & artifacts"]
    F --> G["src/prediction.py\n(Validation + Explanations)"]
    G --> H["app.py\n(4-Page Streamlit Dashboard)"]
```

---

## Project Structure

```text
LRPROJECT/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/                     # Place real Olist CSV files here
│   └── demo/                    # Explicitly labeled DEMO / SYNTHETIC dev CSVs
├── models/
│   ├── cost_model.pkl           # Trained Model A Pipeline
│   ├── delivery_model.pkl       # Trained Model B Pipeline
│   ├── zip_lookup.pkl           # Aggregated ZIP-prefix -> (lat, lng, state)
│   ├── evaluation_artifacts.pkl # Precomputed dashboard & test-eval arrays
│   └── metadata.json            # Data source flag, metrics, schema, defaults
├── notebooks/
│   └── exploratory_analysis.ipynb
├── screenshots/                 # Dashboard screenshots
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train_models.py
│   └── prediction.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Data Preprocessing & Feature Engineering

1. **Duplicate removal & schema validation:** Deduplicates `orders`, `order_items`, `products`, `sellers`, and `customers` by primary keys.
2. **Memory-safe geolocation aggregation:** Filters out corrupted/out-of-Brazil coordinates (`lat ∈ [-35, 6]`, `lon ∈ [-75, -32]`) and aggregates `olist_geolocation_dataset.csv` by ZIP-code prefix using **median** latitude/longitude *before* merging onto sellers and customers.
3. **Engineered features:**
   - `product_volume_cm3` = length × height × width
   - `distance_km` via vectorized **Haversine formula** (invalid/missing coordinates safely produce `NaN` for median imputation)
   - `order_item_count` per order
   - `purchase_weekday` (0–6) and `purchase_month` (1–12)
   - `estimated_shipping_days` = `order_estimated_delivery_date - order_purchase_timestamp` (platform checkout estimate)
   - Top 25 product categories retained cleanly; tail categories grouped as `"other"`
4. **Outlier inspection:** Reports Q1, median, Q3, IQR fences, and outlier counts/percentages transparently without silently deleting valid records.

---

## Machine Learning Models

Both models wrap preprocessing and regression inside a single **Scikit-learn `Pipeline`** using `ColumnTransformer`:
- **Numeric features:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical features:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
- **Estimator:** `LinearRegression()`
- **Split:** 80% train / 20% test (`random_state=42`)

### Model A — Shipping Cost Prediction (`cost_model.pkl`)
- **Target:** `freight_value` (BRL)
- **Inputs:** `price`, `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`, `product_volume_cm3`, `distance_km`, `order_item_count`, `purchase_weekday`, `purchase_month`, `product_category_name`, `seller_state`, `customer_state`
- **Leakage protection:** Explicitly forbids `freight_value`, `order_status`, `order_delivered_customer_date`, `order_delivered_carrier_date`, and `actual_delivery_days`.

### Model B — Delivery Duration Prediction (`delivery_model.pkl`)
- **Target:** `actual_delivery_days` = `(order_delivered_customer_date - order_purchase_timestamp)` in days (filtered strictly to `order_status == "delivered"` with valid positive durations, aggregated to 1 row per order).
- **Inputs:** `distance_km`, `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`, `product_volume_cm3`, `price`, `order_item_count`, `purchase_weekday`, `purchase_month`, `estimated_shipping_days`, `product_category_name`, `seller_state`, `customer_state`
- **Leakage protection:** Explicitly forbids actual delivery timestamps/duration, `order_status`, and `freight_value`.

### Evaluation Methodology & Current Results

Models are evaluated strictly on the held-out 20% test split using **MAE**, **MSE**, **RMSE**, and **R² Score** (never hardcoded).

Current saved run (`DEMO / SYNTHETIC` dataset in `data/demo/`):

| Model | Train Rows | Test Rows | MAE | MSE | RMSE | R² Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A — Shipping Cost (BRL)** | 3,380 | 846 | 2.8690 | 12.9019 | 3.5919 | 0.8473 |
| **Model B — Delivery Duration (days)** | 2,711 | 678 | 2.2903 | 8.2641 | 2.8747 | 0.7082 |

*(Re-run `python src/train_models.py` after adding real Olist CSVs to `data/raw/` to update all saved models, metrics, and README numbers with real dataset results.)*

---

## Installation & Running Locally

```bash
# 1. Create and activate a virtual environment (optional, recommended)
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3A. With real Olist CSVs placed in data/raw/:
python src/train_models.py

# 3B. Or without real CSVs (explicit DEMO / SYNTHETIC dev dataset):
python src/train_models.py --generate-demo

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

---

## Dashboard Pages & Screenshots

1. **Overview Dashboard** — KPI cards, monthly order volume & logistics trends, shipping cost & delivery distributions, top categories by freight cost, and actual vs predicted performance.
2. **Shipping Cost Estimator** — Interactive shipment form with ZIP-prefix route resolution, Haversine distance, BRL estimate, disclaimer, category benchmark comparison, and additive linear contribution chart.
3. **Delivery Time Predictor** — Pre-dispatch input form outputting predicted duration in **days and hours**, benchmark comparison, and factor breakdown.
4. **Model Insights** — Held-out MAE/MSE/RMSE/R² cards, standardized coefficients (with non-causal note), actual vs predicted scatter, residual distribution, residuals vs predicted, error by distance bucket, correlation heatmap, and IQR outlier report.

| Overview Dashboard | Shipping Cost Estimator |
| :---: | :---: |
| ![Overview Dashboard](screenshots/overview.png) | ![Shipping Cost Estimator](screenshots/cost_estimator.png) |

| Delivery Time Predictor | Model Insights |
| :---: | :---: |
| ![Delivery Time Predictor](screenshots/delivery_predictor.png) | ![Model Insights](screenshots/model_insights.png) |

---

## Limitations & Future Improvements

- **Historical estimates only:** Predictions are statistical outputs from historical Brazilian e-commerce data, **not** guaranteed courier quotations or delivery commitments.
- **Unobserved factors:** Traffic, weather, carrier capacity, holidays, and regional strikes are unavailable in the dataset.
- **Linear assumptions:** Multiple Linear Regression captures additive linear associations (coefficients are not causal effects). Non-linear freight pricing tiers and interaction effects remain residual variance.
- **Future improvements:** Compare Ridge/Lasso regularization, log-transform skewed targets, add route-level historical aggregations, incorporate time-based train/test splits, and test tree-based baselines (e.g., `RandomForestRegressor` / `HistGradientBoostingRegressor`) alongside the interpretable linear baseline.
