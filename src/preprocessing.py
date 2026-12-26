"""Reusable, leakage-free data preprocessing pipeline for SupplySense."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    COST_CATEGORICAL_FEATURES,
    COST_NUMERIC_FEATURES,
    COST_TARGET,
    DELIVERY_CATEGORICAL_FEATURES,
    DELIVERY_NUMERIC_FEATURES,
    DELIVERY_TARGET,
)
from src.feature_engineering import (
    add_engineered_features,
    aggregate_geolocation,
    build_zip_lookup,
    normalize_zip_prefix,
)

FORBIDDEN_LEAKAGE_COLUMNS = {
    "order_status",
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "actual_delivery_days",
    "freight_value",
}


def inspect_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """Inspect potential outliers using the 1.5 * IQR rule without silently dropping data."""
    summary: dict[str, dict[str, float]] = {}
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = int(((series < lower) | (series > upper)).sum())
        summary[col] = {
            "q1": round(q1, 2),
            "median": round(float(series.median()), 2),
            "q3": round(q3, 2),
            "lower_fence": round(lower, 2),
            "upper_fence": round(upper, 2),
            "outlier_count": n_outliers,
            "outlier_pct": round(100.0 * n_outliers / len(series), 2),
        }
    return summary


def build_master_dataset(
    tables: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]], dict[str, Any]]:
    """Merge Olist tables cleanly, engineer features, and return preprocessing stats.

    Geolocation is aggregated by ZIP-code prefix before merging to keep memory usage low
    and avoid Cartesian row expansion.
    """
    orders = tables["orders"].drop_duplicates(subset=["order_id"]).copy()
    order_items = tables["order_items"].drop_duplicates(subset=["order_id", "order_item_id"]).copy()
    products = tables["products"].drop_duplicates(subset=["product_id"]).copy()
    sellers = tables["sellers"].drop_duplicates(subset=["seller_id"]).copy()
    customers = tables["customers"].drop_duplicates(subset=["customer_id"]).copy()
    geolocation = tables["geolocation"].copy()

    # Translate Portuguese category names to English if translation table is provided
    if "category_translation" in tables:
        trans = tables["category_translation"].drop_duplicates(subset=["product_category_name"])
        if {"product_category_name", "product_category_name_english"}.issubset(trans.columns):
            products = products.merge(
                trans[["product_category_name", "product_category_name_english"]],
                on="product_category_name",
                how="left",
            )
            products["product_category_name"] = products["product_category_name_english"].fillna(
                products["product_category_name"]
            )
            products = products.drop(columns=["product_category_name_english"])

    # Aggregate geolocation before merging (critical for full Olist ~1M-row geo file)
    geo_agg = aggregate_geolocation(geolocation)
    zip_lookup = build_zip_lookup(geo_agg, sellers, customers)

    # Normalize ZIP prefixes
    sellers["seller_zip_code_prefix"] = normalize_zip_prefix(sellers["seller_zip_code_prefix"])
    customers["customer_zip_code_prefix"] = normalize_zip_prefix(customers["customer_zip_code_prefix"])

    # Count items per order (known at checkout time)
    item_counts = (
        order_items.groupby("order_id", as_index=False)["order_item_id"]
        .count()
        .rename(columns={"order_item_id": "order_item_count"})
    )

    # Merge orders -> order_items -> products -> sellers -> customers
    merged = (
        order_items.merge(orders, on="order_id", how="inner")
        .merge(item_counts, on="order_id", how="left")
        .merge(products, on="product_id", how="left")
        .merge(sellers, on="seller_id", how="left")
        .merge(customers, on="customer_id", how="left")
    )

    # Attach median coordinates for seller & customer ZIP prefixes
    geo_seller = geo_agg.rename(
        columns={
            "geolocation_zip_code_prefix": "seller_zip_code_prefix",
            "lat": "seller_lat",
            "lng": "seller_lng",
        }
    )[["seller_zip_code_prefix", "seller_lat", "seller_lng"]]

    geo_customer = geo_agg.rename(
        columns={
            "geolocation_zip_code_prefix": "customer_zip_code_prefix",
            "lat": "customer_lat",
            "lng": "customer_lng",
        }
    )[["customer_zip_code_prefix", "customer_lat", "customer_lng"]]

    merged = merged.merge(geo_seller, on="seller_zip_code_prefix", how="left")
    merged = merged.merge(geo_customer, on="customer_zip_code_prefix", how="left")

    # Convert financial targets/features safely
    merged["price"] = pd.to_numeric(merged["price"], errors="coerce")
    merged["freight_value"] = pd.to_numeric(merged["freight_value"], errors="coerce")
    merged.loc[merged["price"] < 0, "price"] = np.nan
    merged.loc[merged["freight_value"] < 0, "freight_value"] = np.nan

    # Engineer derived logistics features
    raw_rows_before_features = len(merged)
    enriched, top_categories = add_engineered_features(merged)

    # Outlier inspection on key numeric columns
    outlier_report = inspect_outliers_iqr(
        enriched,
        ["freight_value", "price", "product_weight_g", "distance_km", "actual_delivery_days"],
    )

    stats: dict[str, Any] = {
        "raw_orders": int(len(orders)),
        "raw_order_items": int(len(order_items)),
        "raw_products": int(len(products)),
        "raw_sellers": int(len(sellers)),
        "raw_customers": int(len(customers)),
        "raw_geolocation_rows": int(len(geolocation)),
        "unique_zip_prefixes": int(len(geo_agg)),
        "merged_item_rows": int(raw_rows_before_features),
        "missing_distance_pct": round(float(enriched["distance_km"].isna().mean() * 100.0), 2),
        "top_categories": top_categories,
        "outlier_report": outlier_report,
    }

    return enriched, zip_lookup, stats


def _assert_no_leakage(feature_cols: list[str], target_col: str) -> None:
    leaked = set(feature_cols) & (FORBIDDEN_LEAKAGE_COLUMNS | {target_col})
    if leaked:
        raise ValueError(f"Data leakage detected in features for target '{target_col}': {sorted(leaked)}")


def prepare_cost_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare clean feature matrix X and target y for Model A (Shipping Cost Prediction)."""
    feature_cols = COST_NUMERIC_FEATURES + COST_CATEGORICAL_FEATURES
    _assert_no_leakage(feature_cols, COST_TARGET)

    subset = df.loc[df[COST_TARGET].notna() & (df[COST_TARGET] > 0)].copy()
    subset = subset.loc[subset["price"].notna() & (subset["price"] > 0)].copy()

    X = subset[feature_cols].copy()
    y = subset[COST_TARGET].astype(float).copy()
    return X, y


def prepare_delivery_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare clean feature matrix X and target y for Model B (Delivery Duration Prediction).

    Strictly filters to delivered orders with valid positive delivery durations.
    Uses one row per order (taking primary/aggregated item characteristics) so multi-item
    orders do not artificially duplicate the same delivery target.
    """
    feature_cols = DELIVERY_NUMERIC_FEATURES + DELIVERY_CATEGORICAL_FEATURES
    _assert_no_leakage(feature_cols, DELIVERY_TARGET)

    delivered = df.loc[
        (df["order_status"].astype(str).str.lower() == "delivered")
        & df[DELIVERY_TARGET].notna()
        & (df[DELIVERY_TARGET] > 0)
    ].copy()

    # Aggregate order-level attributes cleanly (1 row per delivered order)
    order_level = (
        delivered.groupby("order_id", as_index=False)
        .agg(
            distance_km=("distance_km", "max"),
            product_weight_g=("product_weight_g", "sum"),
            product_length_cm=("product_length_cm", "max"),
            product_height_cm=("product_height_cm", "max"),
            product_width_cm=("product_width_cm", "max"),
            product_volume_cm3=("product_volume_cm3", "sum"),
            price=("price", "sum"),
            order_item_count=("order_item_count", "first"),
            purchase_weekday=("purchase_weekday", "first"),
            purchase_month=("purchase_month", "first"),
            estimated_shipping_days=("estimated_shipping_days", "first"),
            product_category_name=("product_category_name", "first"),
            seller_state=("seller_state", "first"),
            customer_state=("customer_state", "first"),
            actual_delivery_days=(DELIVERY_TARGET, "first"),
        )
    )

    # Guard against 0.0 sums when all items in an order had missing weight/volume
    order_level.loc[order_level["product_weight_g"] <= 0, "product_weight_g"] = np.nan
    order_level.loc[order_level["product_volume_cm3"] <= 0, "product_volume_cm3"] = np.nan

    X = order_level[feature_cols].copy()
    y = order_level[DELIVERY_TARGET].astype(float).copy()
    return X, y
