"""Data loading utilities for the Olist Brazilian E-Commerce dataset.

Explicitly distinguishes between real Olist CSV files in ``data/raw/`` and
synthetic development CSVs in ``data/demo/``. Real data is NEVER silently
replaced with synthetic data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.config import DEMO_DATA_DIR, OPTIONAL_CSV_FILES, RAW_DATA_DIR, REQUIRED_CSV_FILES

DataSourceType = Literal["real_olist", "synthetic_demo"]


def check_dataset_availability(directory: Path) -> tuple[bool, list[str]]:
    """Check whether all required Olist CSV files exist inside ``directory``."""
    missing = [
        filename
        for filename in REQUIRED_CSV_FILES.values()
        if not (directory / filename).is_file()
    ]
    return len(missing) == 0, missing


def detect_data_source(
    raw_dir: Path = RAW_DATA_DIR,
    demo_dir: Path = DEMO_DATA_DIR,
) -> tuple[DataSourceType | None, Path | None, list[str]]:
    """Inspect ``data/raw/`` first, then ``data/demo/`` without hiding missing real files."""
    raw_ok, raw_missing = check_dataset_availability(raw_dir)
    if raw_ok:
        return "real_olist", raw_dir, []

    demo_ok, _ = check_dataset_availability(demo_dir)
    if demo_ok:
        return "synthetic_demo", demo_dir, raw_missing

    return None, None, raw_missing


def load_olist_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the Olist CSV tables with memory-conscious dtypes where applicable."""
    ok, missing = check_dataset_availability(data_dir)
    if not ok:
        raise FileNotFoundError(
            f"Missing required CSV file(s) in {data_dir}: {', '.join(missing)}"
        )

    tables: dict[str, pd.DataFrame] = {}

    tables["orders"] = pd.read_csv(
        data_dir / REQUIRED_CSV_FILES["orders"],
        usecols=[
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        low_memory=False,
    )

    tables["order_items"] = pd.read_csv(
        data_dir / REQUIRED_CSV_FILES["order_items"],
        usecols=[
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "price",
            "freight_value",
        ],
        dtype={"price": "float32", "freight_value": "float32"},
        low_memory=False,
    )

    tables["products"] = pd.read_csv(
        data_dir / REQUIRED_CSV_FILES["products"],
        usecols=[
            "product_id",
            "product_category_name",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ],
        low_memory=False,
    )

    tables["sellers"] = pd.read_csv(
        data_dir / REQUIRED_CSV_FILES["sellers"],
        usecols=[
            "seller_id",
            "seller_zip_code_prefix",
            "seller_state",
        ],
        low_memory=False,
    )

    tables["customers"] = pd.read_csv(
        data_dir / REQUIRED_CSV_FILES["customers"],
        usecols=[
            "customer_id",
            "customer_zip_code_prefix",
            "customer_state",
        ],
        low_memory=False,
    )

    tables["geolocation"] = pd.read_csv(
        data_dir / REQUIRED_CSV_FILES["geolocation"],
        usecols=[
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_state",
        ],
        dtype={
            "geolocation_lat": "float32",
            "geolocation_lng": "float32",
        },
        low_memory=False,
    )

    translation_path = data_dir / OPTIONAL_CSV_FILES["category_translation"]
    if translation_path.is_file():
        tables["category_translation"] = pd.read_csv(translation_path)

    return tables


def generate_synthetic_demo_dataset(
    output_dir: Path = DEMO_DATA_DIR,
    n_orders: int = 3500,
    seed: int = 42,
) -> Path:
    """Create a clearly separated DEMO / SYNTHETIC Olist-schema dataset for development/testing.

    Writes files into ``data/demo/`` (never ``data/raw/``) so real data is never overwritten
    or misrepresented.
    """
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Representative Brazilian state hubs (realistic city coordinates & ZIP prefixes)
    hubs = [
        ("SP", 1310, -23.5505, -46.6333, 0.30),
        ("RJ", 20040, -22.9068, -43.1729, 0.14),
        ("MG", 30130, -19.9167, -43.9345, 0.11),
        ("RS", 90010, -30.0346, -51.2177, 0.08),
        ("PR", 80010, -25.4284, -49.2733, 0.08),
        ("SC", 88010, -27.5954, -48.5480, 0.06),
        ("BA", 40020, -12.9714, -38.5014, 0.06),
        ("PE", 50010, -8.0476, -34.8770, 0.04),
        ("CE", 60025, -3.7319, -38.5267, 0.04),
        ("GO", 74003, -16.6869, -49.2648, 0.04),
        ("DF", 70040, -15.7942, -47.8822, 0.03),
        ("PA", 66010, -1.4558, -48.4902, 0.02),
    ]
    states = [h[0] for h in hubs]
    base_zips = np.array([h[1] for h in hubs])
    base_lats = np.array([h[2] for h in hubs])
    base_lngs = np.array([h[3] for h in hubs])
    probs = np.array([h[4] for h in hubs])
    probs = probs / probs.sum()

    # Geolocation table (multiple points per ZIP prefix)
    geo_rows = []
    zip_catalog = []
    for i, (state, z_base, lat, lng, _) in enumerate(hubs):
        for offset in range(10):
            z_prefix = int(z_base + offset * 37)
            z_lat = float(lat + rng.normal(0, 0.35))
            z_lng = float(lng + rng.normal(0, 0.35))
            zip_catalog.append((state, z_prefix, z_lat, z_lng))
            for _ in range(3):
                geo_rows.append(
                    {
                        "geolocation_zip_code_prefix": z_prefix,
                        "geolocation_lat": round(z_lat + float(rng.normal(0, 0.01)), 6),
                        "geolocation_lng": round(z_lng + float(rng.normal(0, 0.01)), 6),
                        "geolocation_state": state,
                    }
                )
    geolocation_df = pd.DataFrame(geo_rows)

    # Sellers (weighted toward SP/MG/PR/RS/RJ)
    seller_hub_probs = np.array([0.45, 0.11, 0.12, 0.07, 0.10, 0.06, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01])
    seller_hub_probs = seller_hub_probs / seller_hub_probs.sum()
    n_sellers = 140
    seller_rows = []
    for i in range(n_sellers):
        hub_idx = int(rng.choice(len(hubs), p=seller_hub_probs))
        offset = int(rng.integers(0, 10))
        state, z_prefix, z_lat, z_lng = zip_catalog[hub_idx * 10 + offset]
        seller_rows.append(
            {
                "seller_id": f"demo_seller_{i:04d}",
                "seller_zip_code_prefix": z_prefix,
                "seller_state": state,
                "_lat": z_lat,
                "_lng": z_lng,
            }
        )
    sellers_full = pd.DataFrame(seller_rows)

    # Customers
    customer_rows = []
    for i in range(n_orders):
        hub_idx = int(rng.choice(len(hubs), p=probs))
        offset = int(rng.integers(0, 10))
        state, z_prefix, z_lat, z_lng = zip_catalog[hub_idx * 10 + offset]
        customer_rows.append(
            {
                "customer_id": f"demo_cust_{i:05d}",
                "customer_zip_code_prefix": z_prefix,
                "customer_state": state,
                "_lat": z_lat,
                "_lng": z_lng,
            }
        )
    customers_full = pd.DataFrame(customer_rows)

    # Products across realistic Olist-style categories
    category_specs = {
        "bed_bath_table": (1400, 38, 12, 30, 105),
        "health_beauty": (450, 20, 12, 14, 125),
        "sports_leisure": (1800, 35, 18, 25, 130),
        "furniture_decor": (3800, 52, 22, 38, 115),
        "computers_accessories": (900, 28, 10, 22, 165),
        "housewares": (2400, 36, 18, 28, 95),
        "watches_gifts": (320, 16, 10, 12, 210),
        "telephony": (350, 18, 9, 13, 145),
        "auto": (2900, 42, 20, 30, 155),
        "toys": (1100, 32, 18, 24, 110),
        "cool_stuff": (1300, 30, 16, 24, 140),
        "garden_tools": (3200, 48, 20, 32, 120),
        "baby": (1900, 38, 22, 30, 135),
        "electronics": (750, 24, 12, 18, 150),
        "stationery": (650, 28, 8, 22, 65),
        "fashion_bags_accessories": (600, 26, 14, 20, 88),
        "pet_shop": (2600, 40, 20, 28, 98),
        "perfumery": (380, 18, 12, 12, 118),
    }
    cat_names = list(category_specs.keys())
    n_products = 600
    product_rows = []
    for i in range(n_products):
        cat = cat_names[int(rng.integers(0, len(cat_names)))]
        w_m, l_m, h_m, wd_m, p_m = category_specs[cat]
        product_rows.append(
            {
                "product_id": f"demo_prod_{i:04d}",
                "product_category_name": cat,
                "product_weight_g": round(max(80.0, float(rng.normal(w_m, w_m * 0.35))), 1),
                "product_length_cm": round(max(8.0, float(rng.normal(l_m, l_m * 0.22))), 1),
                "product_height_cm": round(max(3.0, float(rng.normal(h_m, h_m * 0.25))), 1),
                "product_width_cm": round(max(6.0, float(rng.normal(wd_m, wd_m * 0.22))), 1),
                "_base_price": max(15.0, float(rng.lognormal(np.log(p_m), 0.45))),
            }
        )
    products_full = pd.DataFrame(product_rows)

    # Helper Haversine for realistic synthetic freight/duration relationships
    def _dist(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        p1, p2 = np.radians(lat1), np.radians(lat2)
        dp = np.radians(lat2 - lat1)
        dl = np.radians(lng2 - lng1)
        a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        return float(6371.0088 * 2 * np.arctan2(np.sqrt(a), np.sqrt(max(0.0, 1.0 - a))))

    start_date = pd.Timestamp("2017-01-05")
    end_date = pd.Timestamp("2018-08-25")
    total_days_span = (end_date - start_date).days

    state_delay_effect = {
        "SP": -1.4, "RJ": 0.4, "MG": -0.2, "PR": 0.2, "SC": 0.6, "RS": 1.1,
        "GO": 0.9, "DF": 0.6, "BA": 2.4, "PE": 3.1, "CE": 3.4, "PA": 4.8,
    }

    order_rows = []
    item_rows = []
    for i in range(n_orders):
        order_id = f"demo_order_{i:05d}"
        cust = customers_full.iloc[i]
        purchase_offset = float(rng.uniform(0, total_days_span))
        purchase_ts = start_date + pd.Timedelta(days=purchase_offset)

        # Slightly higher volume in later months (realistic growth trend)
        if rng.random() < 0.03:
            order_status = str(rng.choice(["canceled", "shipped", "processing"]))
        else:
            order_status = "delivered"

        n_items = int(rng.choice([1, 2, 3], p=[0.83, 0.13, 0.04]))
        max_dist = 0.0
        total_weight = 0.0
        for item_idx in range(1, n_items + 1):
            prod = products_full.iloc[int(rng.integers(0, n_products))]
            seller = sellers_full.iloc[int(rng.integers(0, n_sellers))]
            dist = _dist(seller["_lat"], seller["_lng"], cust["_lat"], cust["_lng"])
            max_dist = max(max_dist, dist)
            weight_kg = prod["product_weight_g"] / 1000.0
            total_weight += weight_kg
            vol_l = (prod["product_length_cm"] * prod["product_height_cm"] * prod["product_width_cm"]) / 1000.0
            price = round(float(prod["_base_price"] * rng.uniform(0.88, 1.12)), 2)

            # Synthetic freight value formula + realistic noise
            freight = (
                9.8
                + 0.0085 * dist
                + 2.65 * weight_kg
                + 0.18 * vol_l
                + 0.015 * price
                + (2.4 if cust["customer_state"] in {"PA", "CE", "PE", "BA"} else 0.0)
                + float(rng.normal(0, 3.6))
            )
            freight = round(max(4.5, freight), 2)

            item_rows.append(
                {
                    "order_id": order_id,
                    "order_item_id": item_idx,
                    "product_id": prod["product_id"],
                    "seller_id": seller["seller_id"],
                    "price": price,
                    "freight_value": freight,
                }
            )

        month = purchase_ts.month
        seasonal = 2.6 if month in {11, 12} else (-0.5 if month in {1, 2} else 0.0)
        weekend = 0.55 if purchase_ts.weekday() >= 5 else 0.0
        base_duration = (
            6.2
            + 0.0044 * max_dist
            + 0.42 * total_weight
            + 0.45 * (n_items - 1)
            + state_delay_effect.get(cust["customer_state"], 0.0)
            + seasonal
            + weekend
        )
        est_days = max(7.0, round(base_duration * 1.45 + float(rng.normal(4.0, 2.2)), 0))
        est_ts = purchase_ts + pd.Timedelta(days=est_days)

        if order_status == "delivered":
            actual_days = max(1.2, base_duration + float(rng.normal(0, 2.8)))
            delivered_ts = (purchase_ts + pd.Timedelta(days=actual_days)).strftime("%Y-%m-%d %H:%M:%S")
        else:
            delivered_ts = ""

        order_rows.append(
            {
                "order_id": order_id,
                "customer_id": cust["customer_id"],
                "order_status": order_status,
                "order_purchase_timestamp": purchase_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "order_delivered_customer_date": delivered_ts,
                "order_estimated_delivery_date": est_ts.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    # Save CSVs matching exact Olist filenames & schemas (without internal helper columns)
    pd.DataFrame(order_rows).to_csv(output_dir / REQUIRED_CSV_FILES["orders"], index=False)
    pd.DataFrame(item_rows).to_csv(output_dir / REQUIRED_CSV_FILES["order_items"], index=False)
    products_full.drop(columns=["_base_price"]).to_csv(output_dir / REQUIRED_CSV_FILES["products"], index=False)
    sellers_full.drop(columns=["_lat", "_lng"]).to_csv(output_dir / REQUIRED_CSV_FILES["sellers"], index=False)
    customers_full.drop(columns=["_lat", "_lng"]).to_csv(output_dir / REQUIRED_CSV_FILES["customers"], index=False)
    geolocation_df.to_csv(output_dir / REQUIRED_CSV_FILES["geolocation"], index=False)

    # Also write English category translation table for parity with full Olist downloads
    translation_df = pd.DataFrame(
        [
            {"product_category_name": name, "product_category_name_english": name}
            for name in cat_names
        ]
    )
    translation_df.to_csv(output_dir / OPTIONAL_CSV_FILES["category_translation"], index=False)

    # Explicit marker file identifying this folder as synthetic demo data
    (output_dir / "README_DEMO_DATA.txt").write_text(
        "SYNTHETIC / DEMO DEVELOPMENT DATASET\n"
        "Generated solely for testing SupplySense when the real Olist CSV files are not present in data/raw/.\n"
        "Do NOT present these figures as real Olist observations.\n",
        encoding="utf-8",
    )

    return output_dir
