"""SupplySense – Logistics Cost & Delivery Intelligence.

Interactive Streamlit dashboard powered by two independent scikit-learn
Multiple Linear Regression pipelines.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.config import (
    FEATURE_LABELS,
    MONTH_NAMES,
    REQUIRED_CSV_FILES,
    WEEKDAY_NAMES,
)
from src.prediction import (
    load_bundle,
    models_exist,
    predict_delivery_duration,
    predict_shipping_cost,
    resolve_zip_route,
)

# ---------------------------------------------------------------------------
# Page Config & Design Tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SupplySense — Logistics Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0F172A"
NAVY_SOFT = "#1E293B"
BLUE = "#2563EB"
BLUE_LIGHT = "#60A5FA"
BLUE_PALE = "#DBEAFE"
SLATE_TEXT = "#475569"
SLATE_MUTED = "#64748B"
BORDER = "#E2E8F0"
CARD_BG = "#FFFFFF"
CANVAS_BG = "#F8FAFC"
EMERALD = "#059669"
CORAL = "#DC2626"
AMBER = "#D97706"

PLOTLY_TEMPLATE = "plotly_white"

CUSTOM_CSS = f"""
<style>
    /* Global canvas & typography */
    .stApp {{
        background-color: {CANVAS_BG};
        color: {NAVY};
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}
    .main .block-container {{
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }}

    /* Dark Navy SaaS Sidebar */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0B1220 0%, {NAVY} 100%);
        border-right: 1px solid {NAVY_SOFT};
    }}
    [data-testid="stSidebar"] * {{
        color: #E2E8F0;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(148, 163, 184, 0.2);
        margin: 1rem 0;
    }}

    /* Sidebar Navigation Radio -> Clean Pills */
    [data-testid="stSidebar"] [role="radiogroup"] {{
        gap: 0.35rem;
        width: 100%;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 0.58rem 0.9rem;
        width: 100%;
        box-sizing: border-box;
        transition: all 0.15s ease;
        cursor: pointer;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        background-color: rgba(59, 130, 246, 0.14);
        border-color: rgba(96, 165, 250, 0.25);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background-color: rgba(37, 99, 235, 0.28);
        border-color: rgba(96, 165, 250, 0.55);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label p {{
        font-weight: 500;
        font-size: 0.92rem;
        color: #F8FAFC !important;
    }}

    /* Hide radio circle dot in sidebar */
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
        display: none;
    }}

    /* Brand block in sidebar */
    .ss-brand {{
        padding: 0.25rem 0.15rem 0.75rem 0.15rem;
    }}
    .ss-brand-title {{
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF !important;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }}
    .ss-logo-dot {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 30px;
        height: 30px;
        border-radius: 8px;
        background: linear-gradient(135deg, #2563EB 0%, #38BDF8 100%);
        color: #FFFFFF !important;
        font-size: 0.95rem;
        font-weight: 800;
    }}
    .ss-tagline {{
        font-size: 0.78rem;
        color: #94A3B8 !important;
        margin-top: 0.3rem;
        letter-spacing: 0.01em;
    }}

    /* Badges */
    .ss-badge-demo {{
        display: inline-block;
        background-color: rgba(217, 119, 6, 0.2);
        color: #FCD34D !important;
        border: 1px solid rgba(251, 191, 36, 0.45);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        text-transform: uppercase;
    }}
    .ss-badge-real {{
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.18);
        color: #6EE7B7 !important;
        border: 1px solid rgba(52, 211, 153, 0.45);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        text-transform: uppercase;
    }}
    .ss-side-stat {{
        background-color: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        margin-top: 0.5rem;
    }}
    .ss-side-stat-label {{
        font-size: 0.72rem;
        color: #94A3B8 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .ss-side-stat-val {{
        font-size: 1.05rem;
        font-weight: 700;
        color: #FFFFFF !important;
        margin-top: 0.15rem;
    }}

    /* Header & Banner */
    .ss-page-header {{
        margin-bottom: 1.1rem;
    }}
    .ss-page-title {{
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: {NAVY};
        margin: 0;
        line-height: 1.2;
    }}
    .ss-page-subtitle {{
        font-size: 0.94rem;
        color: {SLATE_TEXT};
        margin-top: 0.3rem;
        margin-bottom: 0;
    }}
    .ss-demo-banner {{
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid {AMBER};
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 1.15rem;
        font-size: 0.86rem;
        color: #78350F;
        line-height: 1.45;
    }}

    /* KPI Cards */
    .ss-kpi-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        min-height: 122px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .ss-kpi-label {{
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.045em;
        color: {SLATE_MUTED};
        margin-bottom: 0.35rem;
    }}
    .ss-kpi-value {{
        font-size: 1.62rem;
        font-weight: 800;
        color: {NAVY};
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }}
    .ss-kpi-sub {{
        font-size: 0.78rem;
        color: {SLATE_TEXT};
        margin-top: 0.32rem;
    }}
    .ss-kpi-accent {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 999px;
        margin-right: 0.4rem;
    }}

    /* Panel cards */
    .ss-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }}
    .ss-section-title {{
        font-size: 1.05rem;
        font-weight: 700;
        color: {NAVY};
        margin: 0 0 0.25rem 0;
    }}
    .ss-section-caption {{
        font-size: 0.82rem;
        color: {SLATE_MUTED};
        margin: 0 0 0.75rem 0;
    }}

    /* Prediction Hero Result Card */
    .ss-hero-result {{
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #FFFFFF;
        border-radius: 16px;
        padding: 1.45rem 1.6rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        margin-bottom: 1rem;
    }}
    .ss-hero-label {{
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #BFDBFE;
        font-weight: 600;
    }}
    .ss-hero-value {{
        font-size: 2.55rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.1;
        margin: 0.28rem 0 0.35rem 0;
        color: #FFFFFF;
        font-variant-numeric: tabular-nums;
    }}
    .ss-hero-meta {{
        font-size: 0.88rem;
        color: #E2E8F0;
    }}
    .ss-disclaimer {{
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        font-size: 0.81rem;
        color: #1E3A8A;
        margin-bottom: 0.9rem;
    }}
    .ss-route-pill {{
        background: #F1F5F9;
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 0.65rem 0.95rem;
        font-size: 0.86rem;
        color: {NAVY};
        margin-bottom: 0.8rem;
    }}

    /* Primary Buttons */
    .stButton > button[kind="primary"] {{
        background: {BLUE};
        border: 1px solid {BLUE};
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.25rem;
        box-shadow: 0 1px 2px rgba(37, 99, 235, 0.25);
    }}
    .stButton > button[kind="primary"]:hover {{
        background: #1D4ED8;
        border-color: #1D4ED8;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Data & Formatting Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained SupplySense models...")
def get_bundle() -> dict[str, Any]:
    return load_bundle()


def prettify_feature(name: str) -> str:
    """Turn pipeline feature identifiers into clean human-readable labels."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("product_category_name_"):
        return "Category: " + name.replace("product_category_name_", "").replace("_", " ").title()
    if name.startswith("seller_state_"):
        return "Seller State: " + name.replace("seller_state_", "")
    if name.startswith("customer_state_"):
        return "Customer State: " + name.replace("customer_state_", "")
    return name.replace("_", " ").title()


def render_kpi_card(label: str, value: str, sub: str, dot_color: str = BLUE) -> None:
    st.markdown(
        f"""
        <div class="ss-kpi-card">
            <div class="ss-kpi-label"><span class="ss-kpi-accent" style="background:{dot_color};"></span>{label}</div>
            <div class="ss-kpi-value">{value}</div>
            <div class="ss-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, is_demo: bool) -> None:
    st.markdown(
        f"""
        <div class="ss-page-header">
            <div class="ss-page-title">{title}</div>
            <div class="ss-page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if is_demo:
        req_list = ", ".join(REQUIRED_CSV_FILES.values())
        st.markdown(
            f"""
            <div class="ss-demo-banner">
                <strong>DEMO / SYNTHETIC DATA ACTIVE:</strong> Real Olist Brazilian E-Commerce CSV files were not found in
                <code>data/raw/</code>. The figures and models shown below are trained on a clearly separated synthetic
                development dataset in <code>data/demo/</code> for testing. To switch to real data, place
                <code>{req_list}</code> inside <code>data/raw/</code> and re-run <code>python src/train_models.py</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )


def style_plotly(fig: go.Figure, height: int = 340, margin_t: int = 44) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=16, r=24, t=margin_t, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY, size=12),
        title=dict(font=dict(size=14, color=NAVY, weight=700), x=0.01, xanchor="left", y=0.97, yanchor="top"),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor=BORDER, zerolinecolor=BORDER)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor=BORDER, zerolinecolor=BORDER)
    return fig


def make_contribution_chart(contributions: list[dict[str, Any]], unit: str, title: str) -> go.Figure:
    df_c = pd.DataFrame(contributions)
    if df_c.empty:
        fig = go.Figure()
        fig.add_annotation(text="No active non-zero contributions.", showarrow=False)
        return style_plotly(fig, height=280)

    df_c["label"] = df_c["feature"].apply(prettify_feature)
    df_c = df_c.sort_values("contribution", ascending=True)
    colors = [BLUE if v >= 0 else "#64748B" for v in df_c["contribution"]]

    fig = go.Figure(
        go.Bar(
            x=df_c["contribution"],
            y=df_c["label"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.2f} {unit}" for v in df_c["contribution"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Impact: %{x:+.3f} " + unit + "<extra></extra>",
        )
    )
    fig.update_layout(title=title, xaxis_title=f"Additive Contribution ({unit})", yaxis_title="")
    fig.add_vline(x=0, line_width=1.2, line_color=NAVY)
    return style_plotly(fig, height=max(290, 34 * len(df_c) + 70))


def make_actual_vs_pred_fig(
    y_true: list[float],
    y_pred: list[float],
    title: str,
    unit: str,
    color: str = BLUE,
) -> go.Figure:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    lo = float(min(yt.min(), yp.min()))
    hi = float(max(yt.max(), yp.max()))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yt,
            y=yp,
            mode="markers",
            name="Test Predictions",
            marker=dict(color=color, opacity=0.45, size=5),
            hovertemplate=f"Actual: %{{x:.2f}} {unit}<br>Predicted: %{{y:.2f}} {unit}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=NAVY, width=1.6, dash="dash"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=f"Actual ({unit})",
        yaxis_title=f"Predicted ({unit})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return style_plotly(fig, height=355, margin_t=62)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
if not models_exist():
    st.error(
        "Trained models were not found in `models/`. Run `python src/train_models.py` "
        "(or `python src/train_models.py --generate-demo` for synthetic dev data) first."
    )
    st.stop()

bundle = get_bundle()
metadata = bundle["metadata"]
artifacts = bundle["artifacts"]
zip_lookup = bundle["zip_lookup"]
is_demo = bool(metadata.get("is_demo", True))

cost_meta = metadata["models"]["cost"]
del_meta = metadata["models"]["delivery"]
kpis = artifacts["dashboard"]["kpis"]

with st.sidebar:
    st.markdown(
        """
        <div class="ss-brand">
            <div class="ss-brand-title"><span class="ss-logo-dot">S</span> SupplySense</div>
            <div class="ss-tagline">Intelligent Logistics. Smarter Decisions.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_demo:
        st.markdown('<span class="ss-badge-demo">Demo / Synthetic Data</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="ss-badge-real">Real Olist Dataset</span>', unsafe_allow_html=True)

    st.markdown("---")

    page_options = [
        "Overview",
        "Shipping Cost Estimator",
        "Delivery Time Predictor",
        "Model Insights",
    ]
    _page_slugs = {
        "overview": "Overview",
        "cost": "Shipping Cost Estimator",
        "delivery": "Delivery Time Predictor",
        "insights": "Model Insights",
    }
    _initial_page = _page_slugs.get(str(st.query_params.get("page", "")).lower(), "Overview")
    page = st.radio(
        "Navigation",
        page_options,
        index=page_options.index(_initial_page),
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div class="ss-side-stat">
            <div class="ss-side-stat-label">Shipping Cost Model</div>
            <div class="ss-side-stat-val">R² {cost_meta['metrics']['r2']:.3f}</div>
            <div style="font-size:0.74rem; color:#94A3B8;">MAE R$ {cost_meta['metrics']['mae']:.2f}</div>
        </div>
        <div class="ss-side-stat">
            <div class="ss-side-stat-label">Delivery Time Model</div>
            <div class="ss-side-stat-val">R² {del_meta['metrics']['r2']:.3f}</div>
            <div style="font-size:0.74rem; color:#94A3B8;">MAE {del_meta['metrics']['mae']:.2f} days</div>
        </div>
        <div style="font-size:0.72rem; color:#64748B; margin-top:1.1rem; line-height:1.45;">
            Powered by scikit-learn<br>
            Multiple Linear Regression<br>
            Split: {int((1 - metadata['test_size']) * 100)}/{int(metadata['test_size'] * 100)} train/test
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW DASHBOARD
# ---------------------------------------------------------------------------
if page == "Overview":
    render_page_header(
        "Overview Dashboard",
        "Executive snapshot of historical order logistics, shipping costs, delivery performance, and model fit.",
        is_demo=is_demo,
    )

    # Top KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Total Orders",
            f"{kpis['total_orders']:,}",
            f"{kpis['delivered_orders']:,} delivered ({kpis['total_items']:,} items)",
            BLUE,
        )
    with c2:
        render_kpi_card(
            "Avg Shipping Cost",
            f"R$ {kpis['avg_freight']:.2f}",
            f"Median R$ {kpis['median_freight']:.2f} · σ R$ {kpis['std_freight']:.2f}",
            "#0EA5E9",
        )
    with c3:
        render_kpi_card(
            "Avg Delivery Time",
            f"{kpis['avg_delivery_days']:.1f} days",
            f"Median {kpis['median_delivery_days']:.1f} days · {kpis['avg_distance_km']:,.0f} km avg",
            "#6366F1",
        )
    with c4:
        render_kpi_card(
            "Cost Model R²",
            f"{cost_meta['metrics']['r2']:.3f}",
            f"RMSE R$ {cost_meta['metrics']['rmse']:.2f} (n={cost_meta['n_test']:,})",
            EMERALD,
        )
    with c5:
        render_kpi_card(
            "Delivery Model R²",
            f"{del_meta['metrics']['r2']:.3f}",
            f"RMSE {del_meta['metrics']['rmse']:.2f} days (n={del_meta['n_test']:,})",
            EMERALD,
        )

    st.write("")

    # Row 2: Monthly Order Trends + Top Categories by Freight
    trend_col, cat_col = st.columns([1.35, 1.0])

    with trend_col:
        monthly_df = pd.DataFrame(artifacts["dashboard"]["monthly_trends"])
        if not monthly_df.empty:
            fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
            fig_trend.add_trace(
                go.Bar(
                    x=monthly_df["purchase_year_month"],
                    y=monthly_df["order_count"],
                    name="Orders",
                    marker=dict(color="#DBEAFE", line=dict(color="#93C5FD", width=0.5)),
                    hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=monthly_df["purchase_year_month"],
                    y=monthly_df["avg_freight"],
                    name="Avg Freight (BRL)",
                    mode="lines+markers",
                    line=dict(color=BLUE, width=2.4),
                    marker=dict(size=5),
                    hovertemplate="Avg Freight: R$ %{y:.2f}<extra></extra>",
                ),
                secondary_y=True,
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=monthly_df["purchase_year_month"],
                    y=monthly_df["avg_delivery_days"],
                    name="Avg Delivery (days)",
                    mode="lines+markers",
                    line=dict(color=NAVY, width=2.0, dash="dot"),
                    marker=dict(size=5),
                    hovertemplate="Avg Delivery: %{y:.1f} days<extra></extra>",
                ),
                secondary_y=True,
            )
            fig_trend.update_layout(
                title="Historical Order Volume & Logistics Trends",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
                hovermode="x unified",
            )
            fig_trend.update_yaxes(title_text="Order Count", secondary_y=False)
            fig_trend.update_yaxes(title_text="BRL / Days", secondary_y=True)
            st.plotly_chart(style_plotly(fig_trend, height=370, margin_t=62), width="stretch")

    with cat_col:
        cat_df = pd.DataFrame(artifacts["dashboard"]["category_stats"]).head(10).sort_values("avg_freight")
        if not cat_df.empty:
            cat_df["label"] = cat_df["product_category_name"].str.replace("_", " ").str.title()
            max_avg_f = float(cat_df["avg_freight"].max())
            fig_cat = go.Figure(
                go.Bar(
                    x=cat_df["avg_freight"],
                    y=cat_df["label"],
                    orientation="h",
                    marker=dict(color=BLUE, opacity=0.9),
                    text=[f"R$ {v:.2f}" for v in cat_df["avg_freight"]],
                    textposition="outside",
                    cliponaxis=False,
                    customdata=np.stack([cat_df["item_count"], cat_df["avg_weight_g"]], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>Avg Freight: R$ %{x:.2f}"
                        "<br>Items: %{customdata[0]:,}<br>Avg Weight: %{customdata[1]:,.0f} g<extra></extra>"
                    ),
                )
            )
            fig_cat.update_layout(
                title="Top 10 Categories by Avg Freight Cost",
                xaxis_title="Avg Freight (BRL)",
                xaxis=dict(range=[0, max_avg_f * 1.25]),
            )
            st.plotly_chart(style_plotly(fig_cat, height=370, margin_t=50), width="stretch")

    # Row 3: Distributions
    d1, d2 = st.columns(2)
    with d1:
        freight_vals = artifacts["dashboard"]["distributions"]["freight_value"]
        fig_fd = go.Figure(
            go.Histogram(
                x=freight_vals,
                nbinsx=45,
                marker=dict(color="#3B82F6", line=dict(color="#FFFFFF", width=0.6)),
                hovertemplate="R$ %{x:.1f}<br>Count: %{y}<extra></extra>",
            )
        )
        fig_fd.add_vline(
            x=kpis["median_freight"],
            line_dash="dash",
            line_color=NAVY,
            annotation_text=f"Median R$ {kpis['median_freight']:.2f}",
            annotation_position="top right",
        )
        fig_fd.update_layout(
            title="Shipping Cost Distribution (BRL)",
            xaxis_title="Freight Value (BRL)",
            yaxis_title="Frequency",
        )
        st.plotly_chart(style_plotly(fig_fd, height=310), width="stretch")

    with d2:
        del_vals = artifacts["dashboard"]["distributions"]["actual_delivery_days"]
        fig_dd = go.Figure(
            go.Histogram(
                x=del_vals,
                nbinsx=45,
                marker=dict(color="#0F172A", opacity=0.86, line=dict(color="#FFFFFF", width=0.6)),
                hovertemplate="%{x:.1f} days<br>Count: %{y}<extra></extra>",
            )
        )
        fig_dd.add_vline(
            x=kpis["median_delivery_days"],
            line_dash="dash",
            line_color=BLUE,
            annotation_text=f"Median {kpis['median_delivery_days']:.1f} d",
            annotation_position="top right",
        )
        fig_dd.update_layout(
            title="Delivery Duration Distribution (Days)",
            xaxis_title="Actual Delivery Duration (days)",
            yaxis_title="Frequency",
        )
        st.plotly_chart(style_plotly(fig_dd, height=310), width="stretch")

    # Row 4: Actual vs Predicted Performance Overview
    p1, p2 = st.columns(2)
    with p1:
        cs = artifacts["cost_eval"]["sample"]
        st.plotly_chart(
            make_actual_vs_pred_fig(
                cs["y_true"],
                cs["y_pred"],
                f"Shipping Cost: Actual vs Predicted (R² = {cost_meta['metrics']['r2']:.3f})",
                "BRL",
                BLUE,
            ),
            width="stretch",
        )
    with p2:
        ds = artifacts["delivery_eval"]["sample"]
        st.plotly_chart(
            make_actual_vs_pred_fig(
                ds["y_true"],
                ds["y_pred"],
                f"Delivery Duration: Actual vs Predicted (R² = {del_meta['metrics']['r2']:.3f})",
                "days",
                "#0EA5E9",
            ),
            width="stretch",
        )


# ---------------------------------------------------------------------------
# PAGE 2: SHIPPING COST ESTIMATOR
# ---------------------------------------------------------------------------
elif page == "Shipping Cost Estimator":
    render_page_header(
        "Shipping Cost Estimator",
        "Estimate freight cost in Brazilian Real (BRL) using Model A (Multiple Linear Regression).",
        is_demo=is_demo,
    )

    defaults = metadata["defaults"]
    categories = metadata["available_categories"]
    ex_seller_zip = int(metadata["example_zips"]["seller"])
    ex_cust_zip = int(metadata["example_zips"]["customer"])

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown('<div class="ss-section-title">Shipment Details</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ss-section-caption">Enter item specifications and origin/destination ZIP prefixes.</div>',
            unsafe_allow_html=True,
        )

        with st.form("cost_form"):
            f1, f2 = st.columns(2)
            with f1:
                price = st.number_input("Product Price (BRL)", min_value=1.0, max_value=50000.0, value=float(defaults["price"]), step=10.0)
                length_cm = st.number_input("Length (cm)", min_value=1.0, max_value=300.0, value=float(defaults["product_length_cm"]), step=1.0)
                width_cm = st.number_input("Width (cm)", min_value=1.0, max_value=300.0, value=float(defaults["product_width_cm"]), step=1.0)
                seller_zip_str = st.text_input("Seller ZIP Prefix", value=f"{ex_seller_zip:05d}", max_chars=5)
                weekday_name = st.selectbox("Order Weekday", list(WEEKDAY_NAMES.values()), index=2)
            with f2:
                weight_g = st.number_input("Product Weight (grams)", min_value=10.0, max_value=100000.0, value=float(defaults["product_weight_g"]), step=50.0)
                height_cm = st.number_input("Height (cm)", min_value=1.0, max_value=300.0, value=float(defaults["product_height_cm"]), step=1.0)
                item_count = st.number_input("Items in Order", min_value=1, max_value=50, value=1, step=1)
                customer_zip_str = st.text_input("Customer ZIP Prefix", value=f"{ex_cust_zip:05d}", max_chars=5)
                month_name = st.selectbox("Order Month", list(MONTH_NAMES.values()), index=5)

            category = st.selectbox(
                "Product Category",
                categories,
                format_func=lambda s: s.replace("_", " ").title(),
                index=0,
            )

            with st.expander("Advanced: Manual Distance Fallback (if ZIP prefix is unknown)"):
                fallback_dist = st.number_input(
                    "Fallback Distance (km)",
                    min_value=0.0,
                    max_value=6000.0,
                    value=float(defaults["distance_km"]),
                    step=25.0,
                    help="Used only if one or both entered ZIP prefixes are not present in the dataset lookup table.",
                )

            submitted = st.form_submit_button("Estimate Shipping Cost", type="primary", width="stretch")

    with right_col:
        weekday_idx = [k for k, v in WEEKDAY_NAMES.items() if v == weekday_name][0]
        month_idx = [k for k, v in MONTH_NAMES.items() if v == month_name][0]

        route = resolve_zip_route(
            seller_zip_str,
            customer_zip_str,
            zip_lookup,
            fallback_distance_km=fallback_dist,
        )

        if not route["valid"]:
            for err in route["errors"]:
                st.error(err)
        else:
            st.markdown(
                f"""
                <div class="ss-route-pill">
                    <strong>Resolved Route:</strong>
                    ZIP <code>{route['seller_zip']:05d}</code> ({route['seller_state']})
                    &nbsp;→&nbsp;
                    ZIP <code>{route['customer_zip']:05d}</code> ({route['customer_state']})
                    &nbsp;|&nbsp;
                    <strong>Distance:</strong> {route['distance_km']:,.1f} km
                    <span style="color:{SLATE_MUTED};">({route['distance_source']})</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for warn in route["warnings"]:
                st.warning(warn)

        if submitted and route["valid"] and route["distance_km"] is not None:
            try:
                result = predict_shipping_cost(
                    bundle,
                    price=price,
                    product_weight_g=weight_g,
                    product_length_cm=length_cm,
                    product_height_cm=height_cm,
                    product_width_cm=width_cm,
                    distance_km=route["distance_km"],
                    order_item_count=int(item_count),
                    purchase_weekday=weekday_idx,
                    purchase_month=month_idx,
                    product_category_name=category,
                    seller_state=route["seller_state"],
                    customer_state=route["customer_state"],
                )
                st.session_state["last_cost_result"] = (result, route, category)
            except ValueError as exc:
                st.error(f"Invalid input: {exc}")

        if "last_cost_result" in st.session_state:
            res, last_route, last_cat = st.session_state["last_cost_result"]
            pred_brl = res["predicted_cost_brl"]
            diff_pct = ((pred_brl - kpis["avg_freight"]) / max(0.01, kpis["avg_freight"])) * 100.0
            sign_word = "above" if diff_pct >= 0 else "below"

            st.markdown(
                f"""
                <div class="ss-hero-result">
                    <div class="ss-hero-label">Estimated Shipping Cost</div>
                    <div class="ss-hero-value">R$ {pred_brl:,.2f}</div>
                    <div class="ss-hero-meta">
                        {abs(diff_pct):.1f}% {sign_word} historical average (R$ {kpis['avg_freight']:.2f})
                        &nbsp;·&nbsp; ~{res['percentile_rank']}th percentile
                    </div>
                </div>
                <div class="ss-disclaimer">
                    <strong>Note:</strong> This is a statistical estimate generated by a Multiple Linear Regression model
                    trained on historical orders. It is <strong>not</strong> a live courier quotation or guaranteed shipping rate.
                </div>
                """,
                unsafe_allow_html=True,
            )

            if res["was_clamped_at_zero"]:
                st.info(
                    f"Raw linear output was R$ {res['raw_prediction_brl']:.2f}; clamped to R$ 0.00 because shipping cost cannot be negative."
                )

            # Historical comparison metrics
            cat_df = pd.DataFrame(artifacts["dashboard"]["category_stats"])
            cat_row = cat_df.loc[cat_df["product_category_name"] == last_cat]
            cat_avg = float(cat_row["avg_freight"].iloc[0]) if not cat_row.empty else kpis["avg_freight"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Overall Avg Freight", f"R$ {kpis['avg_freight']:.2f}", f"{pred_brl - kpis['avg_freight']:+.2f} BRL")
            m2.metric("Category Avg Freight", f"R$ {cat_avg:.2f}", f"{pred_brl - cat_avg:+.2f} BRL")
            m3.metric("Model Intercept (Base)", f"R$ {res['intercept']:.2f}", "Baseline (scaled avg)")

            st.plotly_chart(
                make_contribution_chart(
                    res["contributions"],
                    "BRL",
                    "Why This Cost? Top Linear Feature Contributions",
                ),
                width="stretch",
            )

            with st.expander("View Top Global Cost Model Coefficients"):
                coef_df = pd.DataFrame(artifacts["cost_eval"]["coefficients"]).head(15).copy()
                coef_df["Feature"] = coef_df["feature"].apply(prettify_feature)
                coef_df["Std. Coefficient (BRL)"] = coef_df["coefficient"].round(4)
                coef_df["Raw Unit Coef (BRL)"] = coef_df["raw_unit_coefficient"].round(5)
                st.dataframe(
                    coef_df[["Feature", "group", "Std. Coefficient (BRL)", "Raw Unit Coef (BRL)"]],
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.markdown(
                """
                <div class="ss-card" style="text-align:center; padding:2.5rem 1.5rem;">
                    <div style="font-size:1.15rem; font-weight:700; color:#0F172A;">Ready to estimate freight cost</div>
                    <div style="font-size:0.88rem; color:#64748B; margin-top:0.35rem;">
                        Adjust shipment dimensions, price, and ZIP prefixes on the left, then click
                        <strong>Estimate Shipping Cost</strong> to generate a model prediction and factor breakdown.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 3: DELIVERY TIME PREDICTOR
# ---------------------------------------------------------------------------
elif page == "Delivery Time Predictor":
    render_page_header(
        "Delivery Time Predictor",
        "Predict order fulfillment duration in days and hours using Model B (pre-dispatch features only).",
        is_demo=is_demo,
    )

    defaults = metadata["defaults"]
    categories = metadata["available_categories"]
    seller_states = metadata["available_seller_states"]
    customer_states = metadata["available_customer_states"]

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown('<div class="ss-section-title">Order Characteristics</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ss-section-caption">No actual delivery timestamps, order status, or freight values are used as inputs.</div>',
            unsafe_allow_html=True,
        )

        with st.form("delivery_form"):
            f1, f2 = st.columns(2)
            with f1:
                distance_km = st.number_input("Geographic Distance (km)", min_value=0.0, max_value=6000.0, value=float(defaults["distance_km"]), step=25.0)
                length_cm = st.number_input("Length (cm)", min_value=1.0, max_value=300.0, value=float(defaults["product_length_cm"]), step=1.0)
                width_cm = st.number_input("Width (cm)", min_value=1.0, max_value=300.0, value=float(defaults["product_width_cm"]), step=1.0)
                price = st.number_input("Order Value / Price (BRL)", min_value=1.0, max_value=50000.0, value=float(defaults["price"]), step=10.0)
                seller_state = st.selectbox("Seller State", seller_states, index=seller_states.index("SP") if "SP" in seller_states else 0)
                weekday_name = st.selectbox("Purchase Weekday", list(WEEKDAY_NAMES.values()), index=2)
            with f2:
                weight_g = st.number_input("Total Weight (grams)", min_value=10.0, max_value=100000.0, value=float(defaults["product_weight_g"]), step=50.0)
                height_cm = st.number_input("Height (cm)", min_value=1.0, max_value=300.0, value=float(defaults["product_height_cm"]), step=1.0)
                item_count = st.number_input("Items in Order", min_value=1, max_value=50, value=1, step=1)
                est_window = st.number_input(
                    "Platform Est. Window (days)",
                    min_value=1.0,
                    max_value=120.0,
                    value=float(defaults["estimated_shipping_days"]),
                    step=1.0,
                    help="Checkout-time carrier/platform estimate (order_estimated_delivery_date - purchase_date).",
                )
                customer_state = st.selectbox("Customer State", customer_states, index=customer_states.index("RJ") if "RJ" in customer_states else 0)
                month_name = st.selectbox("Purchase Month", list(MONTH_NAMES.values()), index=5)

            category = st.selectbox(
                "Product Category",
                categories,
                format_func=lambda s: s.replace("_", " ").title(),
                index=0,
            )

            submitted = st.form_submit_button("Predict Delivery Time", type="primary", width="stretch")

    with right_col:
        weekday_idx = [k for k, v in WEEKDAY_NAMES.items() if v == weekday_name][0]
        month_idx = [k for k, v in MONTH_NAMES.items() if v == month_name][0]

        if submitted:
            try:
                result = predict_delivery_duration(
                    bundle,
                    distance_km=distance_km,
                    product_weight_g=weight_g,
                    product_length_cm=length_cm,
                    product_height_cm=height_cm,
                    product_width_cm=width_cm,
                    purchase_weekday=weekday_idx,
                    purchase_month=month_idx,
                    price=price,
                    order_item_count=int(item_count),
                    estimated_shipping_days=est_window,
                    product_category_name=category,
                    seller_state=seller_state,
                    customer_state=customer_state,
                )
                st.session_state["last_delivery_result"] = result
            except ValueError as exc:
                st.error(f"Invalid input: {exc}")

        if "last_delivery_result" in st.session_state:
            res = st.session_state["last_delivery_result"]
            pred_days = res["predicted_days"]
            pred_hours = res["predicted_hours"]
            diff_days = pred_days - kpis["avg_delivery_days"]
            faster_slower = "slower" if diff_days >= 0 else "faster"

            st.markdown(
                f"""
                <div class="ss-hero-result" style="background: linear-gradient(135deg, #0F172A 0%, #0369A1 100%);">
                    <div class="ss-hero-label">Estimated Delivery Duration</div>
                    <div class="ss-hero-value">{pred_days:.1f} days</div>
                    <div class="ss-hero-meta">
                        ≈ <strong>{pred_hours:,.0f} hours</strong>
                        &nbsp;·&nbsp; {abs(diff_days):.1f} days {faster_slower} than historical avg
                        &nbsp;·&nbsp; ~{res['percentile_rank']}th percentile
                    </div>
                </div>
                <div class="ss-disclaimer">
                    <strong>Note:</strong> Prediction uses strictly pre-delivery features available at order placement.
                    External factors like live traffic, weather, and strikes are not present in this dataset.
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Comparison bar chart vs historical avg & median
            fig_cmp = go.Figure(
                go.Bar(
                    x=["Historical Median", "Historical Average", "Predicted Order"],
                    y=[kpis["median_delivery_days"], kpis["avg_delivery_days"], pred_days],
                    marker=dict(color=["#94A3B8", "#64748B", BLUE], line=dict(width=0)),
                    text=[
                        f"{kpis['median_delivery_days']:.1f} d",
                        f"{kpis['avg_delivery_days']:.1f} d",
                        f"{pred_days:.1f} d",
                    ],
                    textposition="outside",
                )
            )
            fig_cmp.update_layout(
                title="Comparison vs Historical Delivery Benchmarks",
                yaxis_title="Duration (days)",
            )
            st.plotly_chart(style_plotly(fig_cmp, height=250), width="stretch")

            st.plotly_chart(
                make_contribution_chart(
                    res["contributions"],
                    "days",
                    "Top Factors Driving Predicted Delivery Duration",
                ),
                width="stretch",
            )
        else:
            st.markdown(
                """
                <div class="ss-card" style="text-align:center; padding:2.5rem 1.5rem;">
                    <div style="font-size:1.15rem; font-weight:700; color:#0F172A;">Ready to predict delivery window</div>
                    <div style="font-size:0.88rem; color:#64748B; margin-top:0.35rem;">
                        Enter route distance, package dimensions, state pair, and calendar features, then click
                        <strong>Predict Delivery Time</strong> to see estimated days, hours, and model drivers.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 4: MODEL INSIGHTS
# ---------------------------------------------------------------------------
elif page == "Model Insights":
    render_page_header(
        "Model Insights & Evaluation",
        "Transparent diagnostics, test-set evaluation metrics, coefficients, residual behavior, and error analysis.",
        is_demo=is_demo,
    )

    st.info(
        "Interpretation note: Multiple Linear Regression coefficients quantify **linear statistical associations** "
        "holding other encoded features constant — they do **not** necessarily represent causal effects."
    )

    tab_cost, tab_del, tab_comp = st.tabs(
        ["Shipping Cost Model (BRL)", "Delivery Duration Model (Days)", "Comparison & Correlations"]
    )

    def _render_model_tab(meta: dict[str, Any], eval_data: dict[str, Any], unit: str, color: str) -> None:
        m = meta["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("MAE", f"{m['mae']:.4f} {unit}", "Mean Absolute Error (test)", color)
        with k2:
            render_kpi_card("MSE", f"{m['mse']:.4f}", f"Squared error ({unit}²)", "#6366F1")
        with k3:
            render_kpi_card("RMSE", f"{m['rmse']:.4f} {unit}", "Root Mean Squared Error", "#0EA5E9")
        with k4:
            render_kpi_card(
                "R² Score",
                f"{m['r2']:.4f}",
                f"Train {meta['n_train']:,} · Test {meta['n_test']:,}",
                EMERALD,
            )

        st.write("")

        # Actual vs Predicted & Residual Distribution
        c1, c2 = st.columns(2)
        sample = eval_data["sample"]
        with c1:
            st.plotly_chart(
                make_actual_vs_pred_fig(
                    sample["y_true"],
                    sample["y_pred"],
                    "Actual vs Predicted (Held-Out Test Sample)",
                    unit,
                    color,
                ),
                width="stretch",
            )
        with c2:
            fig_res = go.Figure(
                go.Histogram(
                    x=sample["residuals"],
                    nbinsx=40,
                    marker=dict(color=color, opacity=0.85, line=dict(color="#FFFFFF", width=0.5)),
                    hovertemplate="Residual: %{x:.2f} " + unit + "<br>Count: %{y}<extra></extra>",
                )
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color=NAVY, line_width=1.4)
            fig_res.update_layout(
                title="Residual Distribution (Actual − Predicted)",
                xaxis_title=f"Residual ({unit})",
                yaxis_title="Frequency",
            )
            st.plotly_chart(style_plotly(fig_res, height=340), width="stretch")

        # Residuals vs Predicted & Error by Distance Bucket
        c3, c4 = st.columns(2)
        with c3:
            fig_rvp = go.Figure(
                go.Scatter(
                    x=sample["y_pred"],
                    y=sample["residuals"],
                    mode="markers",
                    marker=dict(color=NAVY, opacity=0.38, size=5),
                    hovertemplate=f"Predicted: %{{x:.2f}} {unit}<br>Residual: %{{y:.2f}} {unit}<extra></extra>",
                )
            )
            fig_rvp.add_hline(y=0, line_dash="dash", line_color=CORAL, line_width=1.4)
            fig_rvp.update_layout(
                title="Residuals vs Predicted Values",
                xaxis_title=f"Predicted ({unit})",
                yaxis_title=f"Residual ({unit})",
            )
            st.plotly_chart(style_plotly(fig_rvp, height=320), width="stretch")

        with c4:
            bucket_df = pd.DataFrame(eval_data["error_by_distance"])
            if not bucket_df.empty:
                fig_b = go.Figure(
                    go.Bar(
                        x=bucket_df["bucket"],
                        y=bucket_df["mae"],
                        marker=dict(color=color),
                        text=[f"{v:.2f}" for v in bucket_df["mae"]],
                        textposition="outside",
                        customdata=np.stack([bucket_df["count"], bucket_df["mean_residual"]], axis=-1),
                        hovertemplate=(
                            "<b>%{x}</b><br>MAE: %{y:.3f} " + unit
                            + "<br>Test rows: %{customdata[0]:,}<br>Mean bias: %{customdata[1]:+.3f}<extra></extra>"
                        ),
                    )
                )
                fig_b.update_layout(
                    title="Prediction Error (MAE) by Distance Bucket",
                    xaxis_title="Geographic Distance",
                    yaxis_title=f"MAE ({unit})",
                )
                st.plotly_chart(style_plotly(fig_b, height=320), width="stretch")

        # Top Standardized Coefficients
        coef_df = pd.DataFrame(eval_data["coefficients"]).head(16).copy()
        coef_df["label"] = coef_df["feature"].apply(prettify_feature)
        coef_df = coef_df.sort_values("coefficient", ascending=True)
        bar_colors = [BLUE if v >= 0 else "#64748B" for v in coef_df["coefficient"]]
        fig_coef = go.Figure(
            go.Bar(
                x=coef_df["coefficient"],
                y=coef_df["label"],
                orientation="h",
                marker=dict(color=bar_colors),
                text=[f"{v:+.2f}" for v in coef_df["coefficient"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Std. Coefficient: %{x:+.4f}<extra></extra>",
            )
        )
        fig_coef.add_vline(x=0, line_color=NAVY, line_width=1.2)
        fig_coef.update_layout(
            title="Top 16 Standardized Linear Regression Coefficients",
            xaxis_title=f"Effect per 1 SD (numeric) or category indicator ({unit})",
            yaxis_title="",
        )
        st.plotly_chart(style_plotly(fig_coef, height=440), width="stretch")

        # Absolute Error Percentiles
        pcts = eval_data["error_percentiles"]
        st.markdown('<div class="ss-section-title">Absolute Error Percentiles (Test Set)</div>', unsafe_allow_html=True)
        p_cols = st.columns(4)
        for col, (lbl, val) in zip(
            p_cols,
            [("Median (P50)", pcts["p50"]), ("P75 Error", pcts["p75"]), ("P90 Error", pcts["p90"]), ("P95 Error", pcts["p95"])],
        ):
            col.metric(lbl, f"{val:.2f} {unit}")

    with tab_cost:
        _render_model_tab(cost_meta, artifacts["cost_eval"], "BRL", BLUE)

    with tab_del:
        _render_model_tab(del_meta, artifacts["delivery_eval"], "days", "#0EA5E9")

    with tab_comp:
        st.markdown('<div class="ss-section-title">Model Evaluation Summary</div>', unsafe_allow_html=True)
        comp_df = pd.DataFrame(
            [
                {
                    "Model": "Model A — Shipping Cost",
                    "Target": f"{cost_meta['target']} ({cost_meta['unit']})",
                    "Train Rows": cost_meta["n_train"],
                    "Test Rows": cost_meta["n_test"],
                    "MAE": cost_meta["metrics"]["mae"],
                    "MSE": cost_meta["metrics"]["mse"],
                    "RMSE": cost_meta["metrics"]["rmse"],
                    "R² Score": cost_meta["metrics"]["r2"],
                },
                {
                    "Model": "Model B — Delivery Duration",
                    "Target": f"{del_meta['target']} ({del_meta['unit']})",
                    "Train Rows": del_meta["n_train"],
                    "Test Rows": del_meta["n_test"],
                    "MAE": del_meta["metrics"]["mae"],
                    "MSE": del_meta["metrics"]["mse"],
                    "RMSE": del_meta["metrics"]["rmse"],
                    "R² Score": del_meta["metrics"]["r2"],
                },
            ]
        )
        st.dataframe(comp_df, hide_index=True, width="stretch")

        # Correlation Heatmap
        corr_info = artifacts["dashboard"]["correlation_matrix"]
        pretty_cols = [
            c.replace("freight_value", "Freight Cost")
            .replace("actual_delivery_days", "Delivery Days")
            .replace("estimated_shipping_days", "Est. Window")
            .replace("product_weight_g", "Weight (g)")
            .replace("product_volume_cm3", "Volume (cm³)")
            .replace("distance_km", "Distance (km)")
            .replace("order_item_count", "Items")
            .replace("purchase_month", "Month")
            .replace("price", "Price (BRL)")
            for c in corr_info["columns"]
        ]
        fig_corr = px.imshow(
            corr_info["values"],
            x=pretty_cols,
            y=pretty_cols,
            text_auto=".2f",
            color_continuous_scale=[[0.0, "#1E293B"], [0.5, "#F8FAFC"], [1.0, "#2563EB"]],
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(title="Feature & Target Correlation Heatmap (Pearson r)")
        st.plotly_chart(style_plotly(fig_corr, height=460), width="stretch")

        # Outlier inspection table
        outlier_report = metadata.get("preprocessing_stats", {}).get("outlier_report", {})
        if outlier_report:
            st.markdown('<div class="ss-section-title">Preprocessing Outlier Inspection (1.5 × IQR)</div>', unsafe_allow_html=True)
            st.caption("Outliers are inspected and reported transparently rather than silently discarded.")
            out_rows = []
            for col_name, info in outlier_report.items():
                out_rows.append(
                    {
                        "Column": prettify_feature(col_name),
                        "Q1": info["q1"],
                        "Median": info["median"],
                        "Q3": info["q3"],
                        "Upper Fence": info["upper_fence"],
                        "Outlier Count": info["outlier_count"],
                        "Outlier %": f"{info['outlier_pct']:.2f}%",
                    }
                )
            st.dataframe(pd.DataFrame(out_rows), hide_index=True, width="stretch")
