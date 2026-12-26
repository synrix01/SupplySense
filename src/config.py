"""Central configuration for SupplySense paths, dataset schema, and model features."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DEMO_DATA_DIR = DATA_DIR / "demo"
MODELS_DIR = BASE_DIR / "models"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

COST_MODEL_PATH = MODELS_DIR / "cost_model.pkl"
DELIVERY_MODEL_PATH = MODELS_DIR / "delivery_model.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"
ARTIFACTS_PATH = MODELS_DIR / "evaluation_artifacts.pkl"
ZIP_LOOKUP_PATH = MODELS_DIR / "zip_lookup.pkl"

REQUIRED_CSV_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}

OPTIONAL_CSV_FILES = {
    "category_translation": "product_category_name_translation.csv",
}

# Brazil rough bounding box used to drop corrupted geolocation coordinates in real Olist data
BRAZIL_LAT_BOUNDS = (-35.0, 6.0)
BRAZIL_LON_BOUNDS = (-75.0, -32.0)

# Maximum number of product categories retained explicitly (rest grouped as "other")
TOP_N_CATEGORIES = 25

# Model targets
COST_TARGET = "freight_value"
DELIVERY_TARGET = "actual_delivery_days"

# Model A: Shipping Cost Prediction (strictly excludes freight_value and all post-delivery fields)
COST_NUMERIC_FEATURES = [
    "price",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "product_volume_cm3",
    "distance_km",
    "order_item_count",
    "purchase_weekday",
    "purchase_month",
]

COST_CATEGORICAL_FEATURES = [
    "product_category_name",
    "seller_state",
    "customer_state",
]

# Model B: Delivery Duration Prediction (strictly excludes actual delivery timestamps/duration,
# order_status, and freight_value)
DELIVERY_NUMERIC_FEATURES = [
    "distance_km",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "product_volume_cm3",
    "price",
    "order_item_count",
    "purchase_weekday",
    "purchase_month",
    "estimated_shipping_days",
]

DELIVERY_CATEGORICAL_FEATURES = [
    "product_category_name",
    "seller_state",
    "customer_state",
]

# Default split settings
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Friendly labels for UI display
FEATURE_LABELS = {
    "price": "Product Price (BRL)",
    "product_weight_g": "Product Weight (g)",
    "product_length_cm": "Product Length (cm)",
    "product_height_cm": "Product Height (cm)",
    "product_width_cm": "Product Width (cm)",
    "product_volume_cm3": "Product Volume (cm³)",
    "distance_km": "Seller–Customer Distance (km)",
    "order_item_count": "Items in Order",
    "purchase_weekday": "Order Weekday (0=Mon, 6=Sun)",
    "purchase_month": "Order Month (1–12)",
    "estimated_shipping_days": "Estimated Shipping Window (days)",
    "product_category_name": "Product Category",
    "seller_state": "Seller State",
    "customer_state": "Customer State",
}

WEEKDAY_NAMES = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}

MONTH_NAMES = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}
