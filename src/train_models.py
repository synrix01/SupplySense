"""Train, evaluate, and save SupplySense Multiple Linear Regression pipelines."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as `python src/train_models.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ARTIFACTS_PATH,
    COST_CATEGORICAL_FEATURES,
    COST_MODEL_PATH,
    COST_NUMERIC_FEATURES,
    DELIVERY_CATEGORICAL_FEATURES,
    DELIVERY_MODEL_PATH,
    DELIVERY_NUMERIC_FEATURES,
    DEMO_DATA_DIR,
    METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    TEST_SIZE,
    ZIP_LOOKUP_PATH,
)
from src.data_loader import detect_data_source, generate_synthetic_demo_dataset, load_olist_tables
from src.preprocessing import build_master_dataset, prepare_cost_dataset, prepare_delivery_dataset


def build_regression_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Build a scikit-learn Pipeline combining imputation, scaling, OHE, and LinearRegression."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression evaluation metrics from held-out test data."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def extract_coefficients(
    pipeline: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
    top_n: int = 25,
) -> list[dict[str, Any]]:
    """Extract readable model coefficients (standardized for numeric features)."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor: LinearRegression = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    coefs = regressor.coef_

    num_scaler: StandardScaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    num_scales = dict(zip(numeric_features, num_scaler.scale_))

    rows: list[dict[str, Any]] = []
    for raw_name, coef in zip(feature_names, coefs):
        if raw_name.startswith("num__"):
            base_name = raw_name[len("num__"):]
            scale = float(num_scales.get(base_name, 1.0)) or 1.0
            rows.append(
                {
                    "feature": base_name,
                    "group": "numeric",
                    "coefficient": float(coef),
                    "raw_unit_coefficient": float(coef / scale),
                    "abs_coefficient": float(abs(coef)),
                }
            )
        elif raw_name.startswith("cat__"):
            clean_name = raw_name[len("cat__"):]
            rows.append(
                {
                    "feature": clean_name,
                    "group": "categorical",
                    "coefficient": float(coef),
                    "raw_unit_coefficient": float(coef),
                    "abs_coefficient": float(abs(coef)),
                }
            )

    rows.sort(key=lambda r: r["abs_coefficient"], reverse=True)
    return rows[:top_n]


def build_error_by_distance(
    distance_series: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute MAE and mean signed bias across geographic distance buckets."""
    temp = pd.DataFrame(
        {
            "distance_km": pd.to_numeric(distance_series, errors="coerce").to_numpy(),
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )
    temp["abs_error"] = np.abs(temp["y_true"] - temp["y_pred"])
    temp["residual"] = temp["y_true"] - temp["y_pred"]

    bins = [-0.1, 250, 500, 1000, 2000, 100000]
    labels = ["0–250 km", "250–500 km", "500–1,000 km", "1,000–2,000 km", "2,000+ km"]
    temp["bucket"] = pd.cut(temp["distance_km"], bins=bins, labels=labels)

    summary = []
    for label in labels:
        grp = temp.loc[temp["bucket"] == label]
        if grp.empty:
            continue
        summary.append(
            {
                "bucket": label,
                "count": int(len(grp)),
                "mae": round(float(grp["abs_error"].mean()), 3),
                "mean_residual": round(float(grp["residual"].mean()), 3),
                "mean_actual": round(float(grp["y_true"].mean()), 3),
            }
        )
    return summary


def sample_eval_points(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_points: int = 2500,
    seed: int = RANDOM_STATE,
) -> dict[str, list[float]]:
    """Keep a reproducible sample of held-out predictions for fast interactive charts."""
    n = len(y_true)
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_points, replace=False)
        y_t = y_true[idx]
        y_p = y_pred[idx]
    else:
        y_t = y_true
        y_p = y_pred
    residuals = y_t - y_p
    return {
        "y_true": [round(float(v), 4) for v in y_t],
        "y_pred": [round(float(v), 4) for v in y_p],
        "residuals": [round(float(v), 4) for v in residuals],
    }


def compute_dashboard_artifacts(
    enriched: pd.DataFrame,
    cost_y: pd.Series,
    delivery_y: pd.Series,
) -> dict[str, Any]:
    """Precompute lightweight historical aggregates for instant Streamlit rendering."""
    # Order-level table for monthly volume & delivery trends
    orders_unique = enriched.drop_duplicates(subset=["order_id"]).copy()
    delivered_unique = orders_unique.loc[
        (orders_unique["order_status"].astype(str).str.lower() == "delivered")
        & orders_unique["actual_delivery_days"].notna()
    ].copy()

    monthly = (
        enriched.groupby("purchase_year_month", as_index=False)
        .agg(
            order_count=("order_id", "nunique"),
            avg_freight=("freight_value", "mean"),
            avg_delivery_days=("actual_delivery_days", "mean"),
            avg_price=("price", "mean"),
        )
        .sort_values("purchase_year_month")
    )
    monthly = monthly.loc[monthly["purchase_year_month"] != "NaT"].copy()

    # Top categories by average freight value (min 15 items for stability)
    cat_stats = (
        enriched.groupby("product_category_name", as_index=False)
        .agg(
            item_count=("freight_value", "count"),
            avg_freight=("freight_value", "mean"),
            median_freight=("freight_value", "median"),
            avg_price=("price", "mean"),
            avg_weight_g=("product_weight_g", "mean"),
            avg_delivery_days=("actual_delivery_days", "mean"),
        )
    )
    cat_stats = (
        cat_stats.loc[(cat_stats["item_count"] >= 10) & (cat_stats["product_category_name"] != "other")]
        .sort_values("avg_freight", ascending=False)
        .reset_index(drop=True)
    )

    # Compact numeric distributions (sampled if very large for smooth Plotly histograms)
    rng = np.random.default_rng(RANDOM_STATE)

    def _sample_series(s: pd.Series, max_n: int = 8000) -> list[float]:
        arr = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
        if len(arr) > max_n:
            arr = rng.choice(arr, size=max_n, replace=False)
        return [round(float(v), 3) for v in arr]

    # Correlation matrix on numeric features + targets
    corr_cols = [
        "freight_value",
        "actual_delivery_days",
        "estimated_shipping_days",
        "price",
        "product_weight_g",
        "product_volume_cm3",
        "distance_km",
        "order_item_count",
        "purchase_month",
    ]
    available_corr_cols = [c for c in corr_cols if c in enriched.columns]
    corr_matrix = enriched[available_corr_cols].corr(numeric_only=True).round(3).fillna(0.0)

    return {
        "kpis": {
            "total_orders": int(orders_unique["order_id"].nunique()),
            "delivered_orders": int(delivered_unique["order_id"].nunique()),
            "total_items": int(len(enriched)),
            "avg_freight": round(float(cost_y.mean()), 2),
            "median_freight": round(float(cost_y.median()), 2),
            "std_freight": round(float(cost_y.std()), 2),
            "avg_delivery_days": round(float(delivery_y.mean()), 2),
            "median_delivery_days": round(float(delivery_y.median()), 2),
            "std_delivery_days": round(float(delivery_y.std()), 2),
            "avg_distance_km": round(float(enriched["distance_km"].dropna().mean()), 1),
            "avg_price": round(float(enriched["price"].dropna().mean()), 2),
        },
        "monthly_trends": monthly.to_dict(orient="records"),
        "category_stats": cat_stats.to_dict(orient="records"),
        "distributions": {
            "freight_value": _sample_series(cost_y),
            "actual_delivery_days": _sample_series(delivery_y),
            "distance_km": _sample_series(enriched["distance_km"]),
        },
        "correlation_matrix": {
            "columns": list(corr_matrix.columns),
            "values": corr_matrix.values.tolist(),
        },
        "reference_percentiles": {
            "freight_value": [round(float(v), 2) for v in np.quantile(cost_y, np.linspace(0, 1, 21))],
            "actual_delivery_days": [round(float(v), 2) for v in np.quantile(delivery_y, np.linspace(0, 1, 21))],
        },
    }


def train_all(generate_demo_if_missing: bool = False) -> dict[str, Any]:
    """Run the complete end-to-end training pipeline and persist all artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data_source, data_dir, missing_real = detect_data_source(RAW_DATA_DIR, DEMO_DATA_DIR)
    if data_source is None:
        if generate_demo_if_missing:
            print(
                "\n[NOTICE] Real Olist CSV files were NOT found in data/raw/.\n"
                f"Missing: {', '.join(missing_real)}\n"
                "Generating an explicitly labeled DEMO / SYNTHETIC dataset in data/demo/ "
                "for development and testing.\n"
            )
            data_dir = generate_synthetic_demo_dataset(DEMO_DATA_DIR)
            data_source = "synthetic_demo"
        else:
            raise FileNotFoundError(
                "Real Olist CSV files not found in data/raw/ "
                f"(missing: {', '.join(missing_real)}). "
                "Download the dataset from Kaggle and place the CSVs in data/raw/, "
                "or pass --generate-demo to create a clearly labeled synthetic demo dataset."
            )
    elif data_source == "synthetic_demo":
        print(
            "\n[NOTICE] Using DEMO / SYNTHETIC dataset from data/demo/ because real Olist CSVs "
            f"were not found in data/raw/ (missing: {', '.join(missing_real)}).\n"
        )
    else:
        print(f"\n[OK] Loading REAL Olist dataset from {data_dir} ...")

    tables = load_olist_tables(data_dir)
    enriched, zip_lookup, prep_stats = build_master_dataset(tables)

    # 1. Model A: Shipping Cost Prediction
    X_cost, y_cost = prepare_cost_dataset(enriched)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_cost, y_cost, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    cost_pipeline = build_regression_pipeline(COST_NUMERIC_FEATURES, COST_CATEGORICAL_FEATURES)
    cost_pipeline.fit(Xc_train, yc_train)
    yc_pred = cost_pipeline.predict(Xc_test)
    cost_metrics = evaluate_predictions(yc_test.to_numpy(), yc_pred)
    cost_abs_err = np.abs(yc_test.to_numpy() - yc_pred)
    cost_coefs = extract_coefficients(cost_pipeline, COST_NUMERIC_FEATURES, COST_CATEGORICAL_FEATURES, top_n=30)

    # 2. Model B: Delivery Duration Prediction
    X_del, y_del = prepare_delivery_dataset(enriched)
    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        X_del, y_del, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    delivery_pipeline = build_regression_pipeline(DELIVERY_NUMERIC_FEATURES, DELIVERY_CATEGORICAL_FEATURES)
    delivery_pipeline.fit(Xd_train, yd_train)
    yd_pred = delivery_pipeline.predict(Xd_test)
    delivery_metrics = evaluate_predictions(yd_test.to_numpy(), yd_pred)
    delivery_abs_err = np.abs(yd_test.to_numpy() - yd_pred)
    delivery_coefs = extract_coefficients(
        delivery_pipeline, DELIVERY_NUMERIC_FEATURES, DELIVERY_CATEGORICAL_FEATURES, top_n=30
    )

    # Compute default values (medians) for form pre-filling & safe fallbacks
    defaults = {
        "price": round(float(X_cost["price"].median()), 2),
        "product_weight_g": round(float(X_cost["product_weight_g"].median()), 1),
        "product_length_cm": round(float(X_cost["product_length_cm"].median()), 1),
        "product_height_cm": round(float(X_cost["product_height_cm"].median()), 1),
        "product_width_cm": round(float(X_cost["product_width_cm"].median()), 1),
        "distance_km": round(float(X_cost["distance_km"].median()), 1),
        "order_item_count": int(max(1, round(float(X_cost["order_item_count"].median())))),
        "estimated_shipping_days": round(float(X_del["estimated_shipping_days"].median()), 1),
    }

    sample_zips = sorted(zip_lookup.keys())
    seller_states = sorted(set(X_cost["seller_state"].dropna().astype(str).unique().tolist()))
    customer_states = sorted(set(X_cost["customer_state"].dropna().astype(str).unique().tolist()))
    categories = sorted(set(X_cost["product_category_name"].dropna().astype(str).unique().tolist()))

    # Save trained pipelines and lookup table
    joblib.dump(cost_pipeline, COST_MODEL_PATH)
    joblib.dump(delivery_pipeline, DELIVERY_MODEL_PATH)
    joblib.dump(zip_lookup, ZIP_LOOKUP_PATH)

    # Dashboard & evaluation artifacts
    dashboard = compute_dashboard_artifacts(enriched, y_cost, y_del)
    eval_artifacts = {
        "dashboard": dashboard,
        "cost_eval": {
            "sample": sample_eval_points(yc_test.to_numpy(), yc_pred),
            "error_percentiles": {
                "p50": round(float(np.quantile(cost_abs_err, 0.50)), 3),
                "p75": round(float(np.quantile(cost_abs_err, 0.75)), 3),
                "p90": round(float(np.quantile(cost_abs_err, 0.90)), 3),
                "p95": round(float(np.quantile(cost_abs_err, 0.95)), 3),
            },
            "error_by_distance": build_error_by_distance(
                Xc_test["distance_km"], yc_test.to_numpy(), yc_pred
            ),
            "intercept": round(float(cost_pipeline.named_steps["regressor"].intercept_), 4),
            "coefficients": cost_coefs,
        },
        "delivery_eval": {
            "sample": sample_eval_points(yd_test.to_numpy(), yd_pred),
            "error_percentiles": {
                "p50": round(float(np.quantile(delivery_abs_err, 0.50)), 3),
                "p75": round(float(np.quantile(delivery_abs_err, 0.75)), 3),
                "p90": round(float(np.quantile(delivery_abs_err, 0.90)), 3),
                "p95": round(float(np.quantile(delivery_abs_err, 0.95)), 3),
            },
            "error_by_distance": build_error_by_distance(
                Xd_test["distance_km"], yd_test.to_numpy(), yd_pred
            ),
            "intercept": round(float(delivery_pipeline.named_steps["regressor"].intercept_), 4),
            "coefficients": delivery_coefs,
        },
    }
    joblib.dump(eval_artifacts, ARTIFACTS_PATH)

    metadata: dict[str, Any] = {
        "project": "SupplySense",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "is_demo": data_source != "real_olist",
        "data_dir": str(data_dir),
        "missing_real_files": missing_real,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "preprocessing_stats": prep_stats,
        "defaults": defaults,
        "available_categories": categories,
        "available_seller_states": seller_states,
        "available_customer_states": customer_states,
        "example_zips": {
            "seller": int(sample_zips[0]) if sample_zips else 1310,
            "customer": int(sample_zips[-1]) if sample_zips else 20040,
            "count": len(sample_zips),
        },
        "models": {
            "cost": {
                "name": "Shipping Cost Prediction (LinearRegression)",
                "target": "freight_value",
                "unit": "BRL",
                "n_train": int(len(Xc_train)),
                "n_test": int(len(Xc_test)),
                "numeric_features": COST_NUMERIC_FEATURES,
                "categorical_features": COST_CATEGORICAL_FEATURES,
                "metrics": cost_metrics,
                "intercept": round(float(cost_pipeline.named_steps["regressor"].intercept_), 4),
            },
            "delivery": {
                "name": "Delivery Duration Prediction (LinearRegression)",
                "target": "actual_delivery_days",
                "unit": "days",
                "n_train": int(len(Xd_train)),
                "n_test": int(len(Xd_test)),
                "numeric_features": DELIVERY_NUMERIC_FEATURES,
                "categorical_features": DELIVERY_CATEGORICAL_FEATURES,
                "metrics": delivery_metrics,
                "intercept": round(float(delivery_pipeline.named_steps["regressor"].intercept_), 4),
            },
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=" * 64)
    print(f"SupplySense Training Complete | Data Source: {data_source.upper()}")
    print("-" * 64)
    print(
        f"Model A (Shipping Cost - BRL)    | Train: {len(Xc_train):,} | Test: {len(Xc_test):,}\n"
        f"  MAE: {cost_metrics['mae']:.4f} | MSE: {cost_metrics['mse']:.4f} | "
        f"RMSE: {cost_metrics['rmse']:.4f} | R2: {cost_metrics['r2']:.4f}"
    )
    print(
        f"Model B (Delivery Days)          | Train: {len(Xd_train):,} | Test: {len(Xd_test):,}\n"
        f"  MAE: {delivery_metrics['mae']:.4f} | MSE: {delivery_metrics['mse']:.4f} | "
        f"RMSE: {delivery_metrics['rmse']:.4f} | R2: {delivery_metrics['r2']:.4f}"
    )
    print("=" * 64)
    print(f"Saved models and metadata to: {MODELS_DIR}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SupplySense Linear Regression models.")
    parser.add_argument(
        "--generate-demo",
        action="store_true",
        help="Explicitly generate a DEMO/SYNTHETIC dataset in data/demo/ if real Olist CSVs are missing.",
    )
    args = parser.parse_args()
    train_all(generate_demo_if_missing=args.generate_demo)


if __name__ == "__main__":
    main()
