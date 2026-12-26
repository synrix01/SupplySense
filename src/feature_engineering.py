"""Feature engineering utilities for SupplySense, including memory-safe Haversine distance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BRAZIL_LAT_BOUNDS, BRAZIL_LON_BOUNDS, TOP_N_CATEGORIES

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat1: np.ndarray | pd.Series | float,
    lon1: np.ndarray | pd.Series | float,
    lat2: np.ndarray | pd.Series | float,
    lon2: np.ndarray | pd.Series | float,
) -> np.ndarray | float:
    """Compute great-circle distance in kilometers using the Haversine formula.

    Invalid or missing coordinates safely return NaN rather than raising errors.
    """
    def _is_single(x: object) -> bool:
        return x is None or np.isscalar(x)

    is_scalar = _is_single(lat1) and _is_single(lon1) and _is_single(lat2) and _is_single(lon2)

    def _to_float_array(x: object) -> np.ndarray:
        if _is_single(x):
            return pd.to_numeric(pd.Series([x]), errors="coerce").to_numpy(dtype=float)
        return pd.to_numeric(pd.Series(x) if not isinstance(x, pd.Series) else x, errors="coerce").to_numpy(dtype=float)

    lat1_arr = _to_float_array(lat1)
    lon1_arr = _to_float_array(lon1)
    lat2_arr = _to_float_array(lat2)
    lon2_arr = _to_float_array(lon2)

    valid = (
        np.isfinite(lat1_arr)
        & np.isfinite(lon1_arr)
        & np.isfinite(lat2_arr)
        & np.isfinite(lon2_arr)
        & (lat1_arr >= -90.0)
        & (lat1_arr <= 90.0)
        & (lat2_arr >= -90.0)
        & (lat2_arr <= 90.0)
        & (lon1_arr >= -180.0)
        & (lon1_arr <= 180.0)
        & (lon2_arr >= -180.0)
        & (lon2_arr <= 180.0)
    )

    result = np.full(lat1_arr.shape, np.nan, dtype=float)
    if np.any(valid):
        phi1 = np.radians(lat1_arr[valid])
        phi2 = np.radians(lat2_arr[valid])
        dphi = np.radians(lat2_arr[valid] - lat1_arr[valid])
        dlambda = np.radians(lon2_arr[valid] - lon1_arr[valid])

        a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
        a = np.clip(a, 0.0, 1.0)
        c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
        result[valid] = EARTH_RADIUS_KM * c

    return float(result[0]) if is_scalar else result


def aggregate_geolocation(geolocation: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw geolocation coordinates by ZIP-code prefix using medians.

    Filters out invalid/out-of-Brazil coordinates to avoid corrupted typos and
    drastically reduces memory usage before merging with sellers and customers.
    """
    geo = geolocation[
        [
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_state",
        ]
    ].copy()

    geo["geolocation_zip_code_prefix"] = (
        pd.to_numeric(geo["geolocation_zip_code_prefix"], errors="coerce")
        .dropna()
        .astype("Int64")
    )
    geo["geolocation_lat"] = pd.to_numeric(geo["geolocation_lat"], errors="coerce")
    geo["geolocation_lng"] = pd.to_numeric(geo["geolocation_lng"], errors="coerce")

    valid_mask = (
        geo["geolocation_zip_code_prefix"].notna()
        & geo["geolocation_lat"].between(*BRAZIL_LAT_BOUNDS)
        & geo["geolocation_lng"].between(*BRAZIL_LON_BOUNDS)
    )
    geo = geo.loc[valid_mask].copy()
    geo["geolocation_zip_code_prefix"] = geo["geolocation_zip_code_prefix"].astype(int)

    grouped = (
        geo.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(
            lat=("geolocation_lat", "median"),
            lng=("geolocation_lng", "median"),
            state=("geolocation_state", lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown"),
        )
    )
    return grouped


def normalize_zip_prefix(series: pd.Series) -> pd.Series:
    """Normalize ZIP-code prefixes to nullable integers."""
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def add_engineered_features(
    df: pd.DataFrame,
    top_categories: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Create derived logistics features without touching targets or post-delivery leakage."""
    out = df.copy()

    # Product dimensions and volume
    for col in ("product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] < 0, col] = np.nan

    out["product_volume_cm3"] = (
        out["product_length_cm"] * out["product_height_cm"] * out["product_width_cm"]
    )

    # Geographic distance via Haversine formula
    out["distance_km"] = haversine_km(
        out["seller_lat"],
        out["seller_lng"],
        out["customer_lat"],
        out["customer_lng"],
    )

    # Calendar features from purchase timestamp (strictly known at order time)
    purchase_ts = pd.to_datetime(out["order_purchase_timestamp"], errors="coerce")
    out["purchase_weekday"] = purchase_ts.dt.weekday
    out["purchase_month"] = purchase_ts.dt.month
    out["purchase_year_month"] = purchase_ts.dt.to_period("M").astype(str)

    # Estimated shipping duration (known at purchase time from platform estimate)
    est_ts = pd.to_datetime(out["order_estimated_delivery_date"], errors="coerce")
    est_days = (est_ts - purchase_ts).dt.total_seconds() / 86400.0
    out["estimated_shipping_days"] = est_days.where((est_days > 0) & (est_days <= 120), np.nan)

    # Actual delivery duration (TARGET ONLY for Model B; never used as an input feature)
    delivered_ts = pd.to_datetime(out["order_delivered_customer_date"], errors="coerce")
    actual_days = (delivered_ts - purchase_ts).dt.total_seconds() / 86400.0
    out["actual_delivery_days"] = actual_days.where((actual_days > 0) & (actual_days <= 180), np.nan)

    # Clean category labels and keep top N categories for compact, stable OneHotEncoding
    cat_col = out["product_category_name"].fillna("unknown").astype(str).str.strip().str.lower()
    if top_categories is None:
        freq = cat_col[cat_col != "unknown"].value_counts()
        top_categories = freq.head(TOP_N_CATEGORIES).index.tolist()

    out["product_category_name"] = np.where(cat_col.isin(top_categories), cat_col, "other")

    # Clean states
    for state_col in ("seller_state", "customer_state"):
        out[state_col] = (
            out[state_col].fillna("unknown").astype(str).str.strip().str.upper()
        )

    return out, top_categories


def build_zip_lookup(
    geo_agg: pd.DataFrame,
    sellers: pd.DataFrame,
    customers: pd.DataFrame,
) -> dict[int, dict[str, object]]:
    """Build a lightweight ZIP-prefix -> {lat, lng, state} lookup dictionary."""
    lookup: dict[int, dict[str, object]] = {}

    # Seed from aggregated geolocation
    for row in geo_agg.itertuples(index=False):
        lookup[int(row.geolocation_zip_code_prefix)] = {
            "lat": float(row.lat),
            "lng": float(row.lng),
            "state": str(row.state).upper(),
        }

    # Ensure seller/customer states overwrite generic state if present
    for df, zip_col, state_col in (
        (sellers, "seller_zip_code_prefix", "seller_state"),
        (customers, "customer_zip_code_prefix", "customer_state"),
    ):
        for row in df[[zip_col, state_col]].dropna().drop_duplicates(subset=[zip_col]).itertuples(index=False):
            z = int(row[0])
            if z in lookup:
                lookup[z]["state"] = str(row[1]).upper()

    return lookup
