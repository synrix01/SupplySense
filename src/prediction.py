"""Inference, validation, ZIP lookup, and linear explanation helpers for SupplySense."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_PATH,
    COST_CATEGORICAL_FEATURES,
    COST_MODEL_PATH,
    COST_NUMERIC_FEATURES,
    DELIVERY_CATEGORICAL_FEATURES,
    DELIVERY_MODEL_PATH,
    DELIVERY_NUMERIC_FEATURES,
    METADATA_PATH,
    ZIP_LOOKUP_PATH,
)
from src.feature_engineering import haversine_km


def models_exist() -> bool:
    """Return True if all trained artifacts exist on disk."""
    return all(
        path.is_file()
        for path in (
            COST_MODEL_PATH,
            DELIVERY_MODEL_PATH,
            METADATA_PATH,
            ARTIFACTS_PATH,
            ZIP_LOOKUP_PATH,
        )
    )


def load_bundle() -> dict[str, Any]:
    """Load trained models, metadata, evaluation artifacts, and ZIP lookup table."""
    if not models_exist():
        raise FileNotFoundError(
            "Trained model artifacts are missing. Run `python src/train_models.py` first."
        )
    return {
        "cost_model": joblib.load(COST_MODEL_PATH),
        "delivery_model": joblib.load(DELIVERY_MODEL_PATH),
        "metadata": json.loads(METADATA_PATH.read_text(encoding="utf-8")),
        "artifacts": joblib.load(ARTIFACTS_PATH),
        "zip_lookup": joblib.load(ZIP_LOOKUP_PATH),
    }


def resolve_zip_route(
    seller_zip: int | str,
    customer_zip: int | str,
    zip_lookup: dict[int, dict[str, Any]],
    fallback_distance_km: float | None = None,
) -> dict[str, Any]:
    """Resolve seller/customer ZIP prefixes to coordinates, states, and Haversine distance."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        s_zip = int(str(seller_zip).strip())
        if s_zip < 0 or s_zip > 99999:
            errors.append("Seller ZIP code prefix must be between 00000 and 99999.")
    except (ValueError, TypeError):
        s_zip = -1
        errors.append("Seller ZIP code prefix must be a valid integer.")

    try:
        c_zip = int(str(customer_zip).strip())
        if c_zip < 0 or c_zip > 99999:
            errors.append("Customer ZIP code prefix must be between 00000 and 99999.")
    except (ValueError, TypeError):
        c_zip = -1
        errors.append("Customer ZIP code prefix must be a valid integer.")

    seller_info = zip_lookup.get(s_zip) if s_zip >= 0 else None
    customer_info = zip_lookup.get(c_zip) if c_zip >= 0 else None

    if s_zip >= 0 and seller_info is None:
        warnings.append(f"Seller ZIP prefix {s_zip:05d} was not found in the lookup table.")
    if c_zip >= 0 and customer_info is None:
        warnings.append(f"Customer ZIP prefix {c_zip:05d} was not found in the lookup table.")

    distance_km: float | None = None
    distance_source = "haversine"

    if seller_info and customer_info:
        distance_km = round(
            float(
                haversine_km(
                    seller_info["lat"],
                    seller_info["lng"],
                    customer_info["lat"],
                    customer_info["lng"],
                )
            ),
            2,
        )
    elif fallback_distance_km is not None and np.isfinite(fallback_distance_km) and fallback_distance_km >= 0:
        distance_km = round(float(fallback_distance_km), 2)
        distance_source = "fallback"
        warnings.append(
            f"Using fallback distance of {distance_km:,.1f} km because one or both ZIP prefixes were unknown."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "seller_zip": s_zip,
        "customer_zip": c_zip,
        "seller_state": seller_info["state"] if seller_info else "unknown",
        "customer_state": customer_info["state"] if customer_info else "unknown",
        "seller_coords": (seller_info["lat"], seller_info["lng"]) if seller_info else None,
        "customer_coords": (customer_info["lat"], customer_info["lng"]) if customer_info else None,
        "distance_km": distance_km,
        "distance_source": distance_source,
    }


def _explain_linear_prediction(
    pipeline: Any,
    input_df: pd.DataFrame,
    top_k: int = 8,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute exact additive contribution decomposition for a single LinearRegression row."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    Xt = preprocessor.transform(input_df)
    if hasattr(Xt, "toarray"):
        x_vec = Xt.toarray().ravel()
    else:
        x_vec = np.asarray(Xt).ravel()

    coefs = regressor.coef_.ravel()
    intercept = float(regressor.intercept_)
    feature_names = preprocessor.get_feature_names_out()

    contributions = x_vec * coefs
    raw_prediction = float(intercept + contributions.sum())

    rows: list[dict[str, Any]] = []
    for raw_name, contrib in zip(feature_names, contributions):
        if abs(contrib) < 1e-6:
            continue
        if raw_name.startswith("num__"):
            label = raw_name[len("num__"):]
            kind = "numeric"
        elif raw_name.startswith("cat__"):
            label = raw_name[len("cat__"):]
            kind = "categorical"
        else:
            label = raw_name
            kind = "other"
        rows.append(
            {
                "feature": label,
                "kind": kind,
                "contribution": round(float(contrib), 4),
                "abs_contribution": float(abs(contrib)),
            }
        )

    rows.sort(key=lambda r: r["abs_contribution"], reverse=True)
    return raw_prediction, round(intercept, 4), rows[:top_k]


def _estimate_percentile(value: float, quantiles_21: list[float]) -> int:
    """Approximate percentile rank (0–100) from 21 evenly spaced quantile points."""
    if not quantiles_21:
        return 50
    arr = np.asarray(quantiles_21, dtype=float)
    idx = int(np.searchsorted(arr, value, side="right"))
    pct = int(round((idx / max(1, len(arr) - 1)) * 100))
    return max(0, min(100, pct))


def predict_shipping_cost(
    bundle: dict[str, Any],
    *,
    price: float,
    product_weight_g: float,
    product_length_cm: float,
    product_height_cm: float,
    product_width_cm: float,
    distance_km: float,
    order_item_count: int = 1,
    purchase_weekday: int = 2,
    purchase_month: int = 6,
    product_category_name: str = "other",
    seller_state: str = "SP",
    customer_state: str = "RJ",
) -> dict[str, Any]:
    """Validate inputs and predict shipping cost (BRL) using Model A."""
    if price <= 0:
        raise ValueError("Product price must be greater than 0 BRL.")
    if product_weight_g <= 0:
        raise ValueError("Product weight must be greater than 0 grams.")
    if product_length_cm <= 0 or product_height_cm <= 0 or product_width_cm <= 0:
        raise ValueError("All product dimensions (length, height, width) must be greater than 0 cm.")
    if distance_km < 0 or not np.isfinite(distance_km):
        raise ValueError("Distance must be a non-negative finite number.")
    if order_item_count < 1:
        raise ValueError("Order item count must be at least 1.")
    if not (0 <= purchase_weekday <= 6):
        raise ValueError("Purchase weekday must be between 0 (Monday) and 6 (Sunday).")
    if not (1 <= purchase_month <= 12):
        raise ValueError("Purchase month must be between 1 and 12.")

    row = {
        "price": float(price),
        "product_weight_g": float(product_weight_g),
        "product_length_cm": float(product_length_cm),
        "product_height_cm": float(product_height_cm),
        "product_width_cm": float(product_width_cm),
        "product_volume_cm3": float(product_length_cm * product_height_cm * product_width_cm),
        "distance_km": float(distance_km),
        "order_item_count": int(order_item_count),
        "purchase_weekday": int(purchase_weekday),
        "purchase_month": int(purchase_month),
        "product_category_name": str(product_category_name).strip().lower() or "other",
        "seller_state": str(seller_state).strip().upper() or "UNKNOWN",
        "customer_state": str(customer_state).strip().upper() or "UNKNOWN",
    }
    ordered_cols = COST_NUMERIC_FEATURES + COST_CATEGORICAL_FEATURES
    input_df = pd.DataFrame([row])[ordered_cols]

    raw_pred, intercept, contributions = _explain_linear_prediction(
        bundle["cost_model"], input_df, top_k=10
    )
    clamped = raw_pred < 0.0
    final_pred = max(0.0, raw_pred)

    quantiles = bundle["artifacts"]["dashboard"]["reference_percentiles"]["freight_value"]
    percentile = _estimate_percentile(final_pred, quantiles)

    return {
        "predicted_cost_brl": round(float(final_pred), 2),
        "raw_prediction_brl": round(float(raw_pred), 2),
        "was_clamped_at_zero": clamped,
        "intercept": intercept,
        "contributions": contributions,
        "percentile_rank": percentile,
        "input_features": row,
    }


def predict_delivery_duration(
    bundle: dict[str, Any],
    *,
    distance_km: float,
    product_weight_g: float,
    product_length_cm: float,
    product_height_cm: float,
    product_width_cm: float,
    purchase_weekday: int,
    purchase_month: int,
    price: float,
    order_item_count: int = 1,
    estimated_shipping_days: float | None = None,
    product_category_name: str = "other",
    seller_state: str = "SP",
    customer_state: str = "RJ",
) -> dict[str, Any]:
    """Validate inputs and predict delivery duration (days & hours) using Model B."""
    if distance_km < 0 or not np.isfinite(distance_km):
        raise ValueError("Distance must be a non-negative finite number.")
    if product_weight_g <= 0:
        raise ValueError("Product weight must be greater than 0 grams.")
    if product_length_cm <= 0 or product_height_cm <= 0 or product_width_cm <= 0:
        raise ValueError("All product dimensions must be greater than 0 cm.")
    if price <= 0:
        raise ValueError("Product price must be greater than 0 BRL.")
    if order_item_count < 1:
        raise ValueError("Order item count must be at least 1.")
    if not (0 <= purchase_weekday <= 6):
        raise ValueError("Purchase weekday must be between 0 (Monday) and 6 (Sunday).")
    if not (1 <= purchase_month <= 12):
        raise ValueError("Purchase month must be between 1 and 12.")

    default_est = float(bundle["metadata"]["defaults"]["estimated_shipping_days"])
    est_days = default_est if estimated_shipping_days is None else float(estimated_shipping_days)
    if est_days <= 0:
        raise ValueError("Estimated shipping window must be greater than 0 days.")

    row = {
        "distance_km": float(distance_km),
        "product_weight_g": float(product_weight_g),
        "product_length_cm": float(product_length_cm),
        "product_height_cm": float(product_height_cm),
        "product_width_cm": float(product_width_cm),
        "product_volume_cm3": float(product_length_cm * product_height_cm * product_width_cm),
        "price": float(price),
        "order_item_count": int(order_item_count),
        "purchase_weekday": int(purchase_weekday),
        "purchase_month": int(purchase_month),
        "estimated_shipping_days": est_days,
        "product_category_name": str(product_category_name).strip().lower() or "other",
        "seller_state": str(seller_state).strip().upper() or "UNKNOWN",
        "customer_state": str(customer_state).strip().upper() or "UNKNOWN",
    }
    ordered_cols = DELIVERY_NUMERIC_FEATURES + DELIVERY_CATEGORICAL_FEATURES
    input_df = pd.DataFrame([row])[ordered_cols]

    raw_pred, intercept, contributions = _explain_linear_prediction(
        bundle["delivery_model"], input_df, top_k=10
    )
    clamped = raw_pred < 0.5
    final_days = max(0.5, raw_pred)

    quantiles = bundle["artifacts"]["dashboard"]["reference_percentiles"]["actual_delivery_days"]
    percentile = _estimate_percentile(final_days, quantiles)

    return {
        "predicted_days": round(float(final_days), 2),
        "predicted_hours": round(float(final_days * 24.0), 1),
        "raw_prediction_days": round(float(raw_pred), 2),
        "was_clamped": clamped,
        "intercept": intercept,
        "contributions": contributions,
        "percentile_rank": percentile,
        "input_features": row,
    }
