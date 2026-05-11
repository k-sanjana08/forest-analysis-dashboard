"""
STATISTICAL PREDICTION AND VEGETATION ANALYSIS OF FOREST AREA
Single-file Streamlit Dashboard — no pages/ folder, no import issues.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, date
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Forest Analysis Dashboard",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main { background: #0d1117; }

  .stApp { background: linear-gradient(135deg, #0d1117 0%, #0f1e12 100%); }

  .metric-card {
    background: linear-gradient(135deg, #1a2e1a 0%, #0f1e12 100%);
    border: 1px solid #2d5a27;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    margin: 6px 0;
  }
  .metric-card h3 { color: #5dba4f; font-size: 2rem; font-weight: 800; margin: 0; }
  .metric-card p  { color: #8fa88b; font-size: 0.85rem; margin: 4px 0 0 0; letter-spacing: 0.05em; text-transform: uppercase; }

  .section-header {
    color: #5dba4f;
    font-size: 1.3rem;
    font-weight: 700;
    border-left: 4px solid #5dba4f;
    padding-left: 12px;
    margin: 24px 0 16px 0;
  }

  .info-box {
    background: #1a2e1a;
    border: 1px solid #2d5a27;
    border-radius: 8px;
    padding: 16px;
    margin: 10px 0;
    color: #c8d8c4;
  }

  .alert-box {
    background: #2e1a1a;
    border: 1px solid #5a2727;
    border-radius: 8px;
    padding: 16px;
    margin: 10px 0;
    color: #d8c4c4;
  }

  div[data-testid="stTabs"] button {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    color: #8fa88b !important;
  }
  div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #5dba4f !important;
    border-bottom-color: #5dba4f !important;
  }

  .stSidebar { background: #0f1e12 !important; }
  .stSidebar .stMarkdown { color: #c8d8c4; }

  [data-testid="stMetric"] label { color: #8fa88b !important; }
  [data-testid="stMetric"] [data-testid="stMetricValue"] { color: #5dba4f !important; font-weight: 800 !important; }

  h1 { color: #5dba4f !important; font-weight: 800 !important; }
  h2 { color: #4aa33d !important; font-weight: 700 !important; }
  h3 { color: #c8d8c4 !important; font-weight: 600 !important; }

  .stDataFrame { background: #1a2e1a !important; }
  .stDownloadButton > button {
    background: #2d5a27 !important;
    color: #ffffff !important;
    border: 1px solid #5dba4f !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SYNTHETIC DATA ENGINE
# ─────────────────────────────────────────────
def generate_ndvi_map(lat, lon, size=60, seed=42, deforestation_pct=0.0, season_factor=1.0):
    """Generate a realistic synthetic NDVI raster centered on lat/lon."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(x, y)

    # Base terrain with fractal-like noise
    base = (
        0.55 * np.exp(-(xx**2 + yy**2) / 0.6)
        + 0.25 * np.exp(-((xx - 0.3)**2 + (yy + 0.4)**2) / 0.2)
        + 0.20 * np.exp(-((xx + 0.5)**2 + (yy - 0.3)**2) / 0.3)
    )

    noise = rng.normal(0, 0.06, (size, size))
    # River / water body (low NDVI)
    river = np.exp(-((xx * np.cos(0.5) + yy * np.sin(0.5) - 0.1)**2) / 0.005)
    base = base * season_factor + noise - 0.35 * river

    # Simulate deforestation patch
    if deforestation_pct > 0:
        n_patch = int(size * size * deforestation_pct)
        flat_idx = rng.choice(size * size, n_patch, replace=False)
        rows, cols = np.unravel_index(flat_idx, (size, size))
        base[rows, cols] -= rng.uniform(0.4, 0.7, n_patch)

    return np.clip(base, -1, 1)


def classify_ndvi(arr):
    """Return class labels for each pixel."""
    classes = np.full(arr.shape, "Non-Veg", dtype=object)
    classes[arr > 0.6]  = "Dense Forest"
    classes[(arr > 0.4) & (arr <= 0.6)] = "Moderate Forest"
    classes[(arr > 0.2) & (arr <= 0.4)] = "Sparse Veg"
    classes[(arr > 0.0) & (arr <= 0.2)] = "Bare Soil"
    classes[arr <= 0.0] = "Water / Urban"
    return classes


def generate_time_series(lat, lon, start_date, end_date, seed=7):
    """Monthly NDVI/EVI/SAVI/NDWI time series with seasonal pattern."""
    rng = np.random.default_rng(seed + int(abs(lat) * 100))
    months = pd.date_range(start_date, end_date, freq="MS")
    t = np.arange(len(months))

    # Seasonal sine wave — peak in monsoon months
    seasonal = 0.15 * np.sin(2 * np.pi * t / 12 - 1.5) + 0.02 * np.sin(4 * np.pi * t / 12)
    trend    = -0.002 * t  # slight declining trend (deforestation pressure)

    ndvi_base = 0.55 + seasonal + trend + rng.normal(0, 0.03, len(t))
    evi_base  = 0.45 + 0.85 * seasonal + trend + rng.normal(0, 0.025, len(t))
    savi_base = 0.50 + 0.90 * seasonal + trend + rng.normal(0, 0.028, len(t))
    ndwi_base = 0.05 + 0.50 * seasonal + rng.normal(0, 0.04, len(t))
    nbr_base  = 0.40 + 0.80 * seasonal + trend + rng.normal(0, 0.03, len(t))

    df = pd.DataFrame({
        "Date": months,
        "NDVI": np.clip(ndvi_base, -1, 1),
        "EVI":  np.clip(evi_base,  -1, 1),
        "SAVI": np.clip(savi_base, -1, 1),
        "NDWI": np.clip(ndwi_base, -1, 1),
        "NBR":  np.clip(nbr_base,  -1, 1),
    })
    return df


def compute_forest_cover_ha(ndvi_arr, area_km2):
    """Estimate forest cover in hectares."""
    dense   = (ndvi_arr > 0.6).sum()
    moderate = ((ndvi_arr > 0.4) & (ndvi_arr <= 0.6)).sum()
    total   = ndvi_arr.size
    forest_pct = (dense + moderate * 0.6) / total
    return forest_pct * area_km2 * 100   # 1 km² = 100 ha


def mann_kendall_trend(series):
    """Simple Mann-Kendall test (no scipy required)."""
    n = len(series)
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = series[j] - series[i]
            if diff > 0: s += 1
            elif diff < 0: s -= 1
    variance = n * (n - 1) * (2 * n + 5) / 18
    if s > 0:   z = (s - 1) / np.sqrt(variance)
    elif s < 0: z = (s + 1) / np.sqrt(variance)
    else:        z = 0.0
    p = 2 * (1 - min(0.9999, abs(z) / 3))
    trend = "Increasing ↑" if z > 1.96 else ("Decreasing ↓" if z < -1.96 else "No Significant Trend →")
    return {"S": s, "Z": round(z, 3), "p_value": round(p, 4), "trend": trend}


def poly_forecast(series, dates, n_future=6):
    """Polynomial regression forecast."""
    t = np.arange(len(series))
    coeffs = np.polyfit(t, series, 2)
    p = np.poly1d(coeffs)
    fitted = p(t)
    future_t = np.arange(len(series), len(series) + n_future)
    forecast = p(future_t)
    last_date = dates[-1]
    future_dates = pd.date_range(last_date + pd.DateOffset(months=1), periods=n_future, freq="MS")
    residuals = series - fitted
    rmse = np.sqrt(np.mean(residuals**2))
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((series - np.mean(series))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return fitted, forecast, future_dates, r2, rmse


# ─────────────────────────────────────────────
#  COLOUR MAPS
# ─────────────────────────────────────────────
NDVI_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "ndvi", ["#3d1c02", "#a0522d", "#d4a017", "#78c850", "#228b22", "#004d00"]
)
CLASS_COLORS = {
    "Dense Forest":    "#004d00",
    "Moderate Forest": "#228b22",
    "Sparse Veg":      "#78c850",
    "Bare Soil":       "#d4a017",
    "Water / Urban":   "#1a56db",
    "Non-Veg":         "#888888",
}

PLOTLY_TEMPLATE = dict(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0f1e12",
    font=dict(color="#c8d8c4", family="Inter"),
    xaxis=dict(gridcolor="#1e3a1e", linecolor="#2d5a27"),
    yaxis=dict(gridcolor="#1e3a1e", linecolor="#2d5a27"),
)


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌲 Forest Analysis")
    st.markdown("---")

    st.markdown("### 📍 Study Area")
    lat = st.number_input("Latitude",  value=12.9716, step=0.001, format="%.4f")
    lon = st.number_input("Longitude", value=77.5946, step=0.001, format="%.4f")
    area_km2 = st.number_input("Area (km²)", value=100.0, min_value=1.0, max_value=10000.0, step=10.0)

    st.markdown("### 📅 Date Range")
    before_date = st.date_input("Before Date", value=date(2022, 1, 1))
    after_date  = st.date_input("After Date",  value=date(2024, 1, 1))

    if after_date <= before_date:
        st.error("After date must be later than Before date.")
        st.stop()

    st.markdown("### ⚙️ Simulation")
    deforest_pct = st.slider("Deforestation pressure (%)", 0, 60, 15) / 100
    season_label = st.selectbox("Season (After period)", ["Monsoon", "Winter", "Summer", "Post-monsoon"])
    season_map   = {"Monsoon": 1.15, "Winter": 0.85, "Summer": 0.75, "Post-monsoon": 1.0}
    season_factor = season_map[season_label]

    st.markdown("---")
    st.markdown("""
    <div style='color:#8fa88b;font-size:0.78rem;'>
    💡 Synthetic data engine<br>
    Replace <code>generate_ndvi_map()</code> with<br>
    real Sentinel-2 / GEE calls for production use.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  COMPUTE DATA
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def compute_all(lat, lon, area_km2, before_date, after_date, deforest_pct, season_factor):
    ndvi_before = generate_ndvi_map(lat, lon, seed=42, deforestation_pct=0.0, season_factor=1.0)
    ndvi_after  = generate_ndvi_map(lat, lon, seed=42, deforestation_pct=deforest_pct, season_factor=season_factor)
    diff        = ndvi_after - ndvi_before

    ts = generate_time_series(lat, lon, before_date, after_date)

    cover_before = compute_forest_cover_ha(ndvi_before, area_km2)
    cover_after  = compute_forest_cover_ha(ndvi_after,  area_km2)

    mk = mann_kendall_trend(ts["NDVI"].values)

    classes_before = classify_ndvi(ndvi_before)
    classes_after  = classify_ndvi(ndvi_after)

    return ndvi_before, ndvi_after, diff, ts, cover_before, cover_after, mk, classes_before, classes_after

with st.spinner("🛰️ Processing satellite data…"):
    (ndvi_before, ndvi_after, diff, ts,
     cover_before, cover_after, mk,
     classes_before, classes_after) = compute_all(
        lat, lon, area_km2, before_date, after_date, deforest_pct, season_factor
    )


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("# 🌲 Forest Vegetation Analysis Dashboard")
st.markdown(
    f"**Study Area:** {lat:.4f}°N, {lon:.4f}°E  ·  "
    f"**Period:** {before_date} → {after_date}  ·  "
    f"**Area:** {area_km2:.0f} km²"
)
st.markdown("---")

# KPI row
delta_cover = cover_after - cover_before
delta_ndvi  = float(ts["NDVI"].iloc[-1] - ts["NDVI"].iloc[0])
avg_ndvi    = float(ts["NDVI"].mean())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Mean NDVI (Period)",   f"{avg_ndvi:.3f}")
c2.metric("Forest Cover Before",  f"{cover_before:.0f} ha")
c3.metric("Forest Cover After",   f"{cover_after:.0f} ha")
c4.metric("Cover Change",         f"{delta_cover:+.0f} ha",  delta=f"{delta_cover:.0f}")
c5.metric("NDVI Trend",           mk["trend"].split()[0],    delta=f"Z={mk['Z']}")

st.markdown("---")


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️  Overview & Map",
    "🛰️  Change Detection",
    "📈  Time Series & Forecast",
    "🧪  Multi-Index",
    "📋  Statistical Report",
])


# ══════════════════════════════════════════════
#  TAB 1 — OVERVIEW & MAP
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Study Area Overview</div>', unsafe_allow_html=True)

    col_map, col_info = st.columns([2, 1])

    with col_map:
        # Interactive Plotly scatter-map (Scattermapbox — compatible with all plotly versions)
        fig_map = go.Figure(go.Scattermapbox(
            lat=[lat],
            lon=[lon],
            mode="markers+text",
            marker=dict(size=18, color="#5dba4f", opacity=0.9),
            text=["Study Area"],
            textposition="top center",
            textfont=dict(color="#5dba4f", size=13),
            name="Center",
        ))

        # Bounding box (rough approximation: ~0.009° per ~1 km)
        d = np.sqrt(area_km2) / 2 * 0.009
        box_lats = [lat-d, lat+d, lat+d, lat-d, lat-d]
        box_lons = [lon-d, lon-d, lon+d, lon+d, lon-d]
        fig_map.add_trace(go.Scattermapbox(
            lat=box_lats, lon=box_lons, mode="lines",
            line=dict(color="#5dba4f", width=2),
            name="Bounding Box",
        ))

        fig_map.update_layout(
            mapbox=dict(style="open-street-map", center=dict(lat=lat, lon=lon), zoom=9),
            margin=dict(l=0, r=0, t=0, b=0),
            height=420,
            paper_bgcolor="#0d1117",
            legend=dict(font=dict(color="#c8d8c4"), bgcolor="#0f1e12"),
            showlegend=True,
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_info:
        st.markdown(f"""
        <div class="info-box">
        <b>📍 Coordinates</b><br>
        Latitude: {lat:.4f}°<br>
        Longitude: {lon:.4f}°<br><br>
        <b>📐 Area</b><br>
        {area_km2:.1f} km² ({area_km2*100:.0f} ha)<br><br>
        <b>📅 Analysis Period</b><br>
        Before: {before_date}<br>
        After: {after_date}<br>
        Duration: {(after_date - before_date).days} days<br><br>
        <b>🌿 Season (After)</b><br>
        {season_label} (factor {season_factor:.2f})<br><br>
        <b>⚠️ Deforestation</b><br>
        Pressure: {deforest_pct*100:.0f}%
        </div>
        """, unsafe_allow_html=True)

        # Quick NDVI distribution
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=ndvi_before.flatten(), name="Before",
            marker_color="#4aa33d", opacity=0.7, nbinsx=40,
        ))
        fig_dist.add_trace(go.Histogram(
            x=ndvi_after.flatten(), name="After",
            marker_color="#d4a017", opacity=0.7, nbinsx=40,
        ))
        fig_dist.update_layout(
            **PLOTLY_TEMPLATE,
            barmode="overlay", height=200,
            title=dict(text="NDVI Distribution", font=dict(color="#5dba4f", size=13)),
            showlegend=True,
            legend=dict(font=dict(color="#c8d8c4")),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    # NDVI heatmap preview
    st.markdown('<div class="section-header">NDVI Spatial Overview</div>', unsafe_allow_html=True)
    fig_heat, axes = plt.subplots(1, 2, figsize=(14, 4), facecolor="#0d1117")
    for ax, data, label in [(axes[0], ndvi_before, f"Before — {before_date}"),
                             (axes[1], ndvi_after,  f"After — {after_date}")]:
        im = ax.imshow(data, cmap=NDVI_CMAP, vmin=-0.1, vmax=0.8, interpolation="bilinear")
        ax.set_title(label, color="#5dba4f", fontsize=11, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="#c8d8c4")
        ax.figure.axes[-1].tick_params(colors="#c8d8c4")
    plt.tight_layout(pad=0.5)
    st.pyplot(fig_heat, use_container_width=True)
    plt.close(fig_heat)


# ══════════════════════════════════════════════
#  TAB 2 — CHANGE DETECTION
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">NDVI Change Detection Analysis</div>', unsafe_allow_html=True)

    # Side-by-side NDVI + diff
    fig_cd, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#0d1117")

    im0 = axes[0].imshow(ndvi_before, cmap=NDVI_CMAP, vmin=-0.1, vmax=0.8, interpolation="bilinear")
    axes[0].set_title(f"NDVI Before\n{before_date}", color="#5dba4f", fontweight="bold")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(ndvi_after, cmap=NDVI_CMAP, vmin=-0.1, vmax=0.8, interpolation="bilinear")
    axes[1].set_title(f"NDVI After\n{after_date}", color="#5dba4f", fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    diff_cmap = mcolors.LinearSegmentedColormap.from_list("diff", ["#c0392b", "#ecf0f1", "#27ae60"])
    im2 = axes[2].imshow(diff, cmap=diff_cmap, vmin=-0.6, vmax=0.6, interpolation="bilinear")
    axes[2].set_title("NDVI Difference\n(After − Before)", color="#5dba4f", fontweight="bold")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_facecolor("#0d1117")
        for spine in ax.spines.values(): spine.set_visible(False)
    plt.tight_layout(pad=0.5)
    st.pyplot(fig_cd, use_container_width=True)
    plt.close(fig_cd)

    # Classification maps
    st.markdown('<div class="section-header">Land Cover Classification</div>', unsafe_allow_html=True)

    class_labels = list(CLASS_COLORS.keys())
    class_to_int = {c: i for i, c in enumerate(class_labels)}
    cmap_cls = mcolors.ListedColormap(list(CLASS_COLORS.values()))

    def cls_to_arr(cls_map):
        return np.vectorize(class_to_int.get)(cls_map)

    legend_patches = [Patch(color=v, label=k) for k, v in CLASS_COLORS.items()]

    fig_cls, axes2 = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0d1117")
    for ax, cls_map, label in [(axes2[0], classes_before, f"Before — {before_date}"),
                                (axes2[1], classes_after,  f"After — {after_date}")]:
        ax.imshow(cls_to_arr(cls_map), cmap=cmap_cls, vmin=0, vmax=len(class_labels)-1, interpolation="nearest")
        ax.set_title(label, color="#5dba4f", fontweight="bold")
        ax.axis("off")
        ax.set_facecolor("#0d1117")

    axes2[1].legend(handles=legend_patches, loc="lower right",
                    fontsize=8, framealpha=0.7, facecolor="#0f1e12",
                    labelcolor="#c8d8c4")
    plt.tight_layout(pad=0.5)
    st.pyplot(fig_cls, use_container_width=True)
    plt.close(fig_cls)

    # Class area charts
    col_b, col_a = st.columns(2)
    def class_counts(cls_map, area_km2):
        total = cls_map.size
        result = {}
        for c in class_labels:
            pct = (cls_map == c).sum() / total
            result[c] = pct * area_km2 * 100
        return result

    cnt_before = class_counts(classes_before, area_km2)
    cnt_after  = class_counts(classes_after,  area_km2)

    def donut(counts, title):
        labels = list(counts.keys())
        values = list(counts.values())
        colors = [CLASS_COLORS[l] for l in labels]
        fig = go.Figure(go.Pie(
            labels=labels, values=[round(v, 1) for v in values],
            hole=0.55, marker=dict(colors=colors, line=dict(color="#0d1117", width=2)),
            textfont=dict(color="#ffffff", size=11),
        ))
        fig.update_layout(
            **PLOTLY_TEMPLATE, height=300,
            title=dict(text=title, font=dict(color="#5dba4f", size=13)),
            showlegend=True, legend=dict(font=dict(color="#c8d8c4"), x=1.0),
            margin=dict(l=0, r=80, t=40, b=0),
        )
        return fig

    with col_b: st.plotly_chart(donut(cnt_before, f"Before {before_date}"), use_container_width=True)
    with col_a: st.plotly_chart(donut(cnt_after,  f"After {after_date}"),  use_container_width=True)

    # Change summary table
    st.markdown('<div class="section-header">Cover Change Summary</div>', unsafe_allow_html=True)
    summary_rows = []
    for cls in class_labels:
        b = cnt_before.get(cls, 0)
        a = cnt_after.get(cls, 0)
        summary_rows.append({"Land Class": cls, "Before (ha)": round(b,1),
                              "After (ha)": round(a,1), "Change (ha)": round(a-b,1),
                              "Change (%)": round((a-b)/b*100 if b > 0 else 0, 1)})
    df_summary = pd.DataFrame(summary_rows)
    st.dataframe(df_summary, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════
#  TAB 3 — TIME SERIES & FORECAST
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Vegetation Index Time Series</div>', unsafe_allow_html=True)

    idx_choice = st.multiselect("Select Indices", ["NDVI","EVI","SAVI","NDWI","NBR"],
                                default=["NDVI","EVI"], key="ts_idx")
    if not idx_choice:
        st.warning("Select at least one index.")
    else:
        colors_idx = {"NDVI":"#5dba4f","EVI":"#4fc3f7","SAVI":"#ffb74d","NDWI":"#7986cb","NBR":"#ef5350"}

        fig_ts = go.Figure()
        for idx in idx_choice:
            fig_ts.add_trace(go.Scatter(
                x=ts["Date"], y=ts[idx],
                mode="lines+markers", name=idx,
                line=dict(color=colors_idx[idx], width=2),
                marker=dict(size=5),
            ))
        fig_ts.update_layout(
            **PLOTLY_TEMPLATE, height=380,
            title=dict(text="Monthly Vegetation Indices", font=dict(color="#5dba4f", size=15)),
            xaxis_title="Date", yaxis_title="Index Value",
            legend=dict(font=dict(color="#c8d8c4")),
            margin=dict(l=0, r=0, t=50, b=0),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    # Forecast
    st.markdown('<div class="section-header">Polynomial Forecast (NDVI)</div>', unsafe_allow_html=True)
    n_fore = st.slider("Forecast months ahead", 3, 24, 12)

    fitted, forecast_vals, future_dates, r2, rmse = poly_forecast(
        ts["NDVI"].values, ts["Date"].values, n_fore
    )

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=ts["Date"], y=ts["NDVI"],
                                mode="lines+markers", name="Observed",
                                line=dict(color="#5dba4f", width=2), marker=dict(size=5)))
    fig_fc.add_trace(go.Scatter(x=ts["Date"], y=fitted,
                                mode="lines", name="Fitted",
                                line=dict(color="#ffb74d", width=2, dash="dot")))
    fig_fc.add_trace(go.Scatter(x=future_dates, y=forecast_vals,
                                mode="lines+markers", name="Forecast",
                                line=dict(color="#ef5350", width=2, dash="dash"),
                                marker=dict(size=6, symbol="diamond")))

    # Confidence band (±1 RMSE)
    upper = forecast_vals + rmse
    lower = forecast_vals - rmse
    fig_fc.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill="toself", fillcolor="rgba(239,83,80,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="±1 RMSE Band", showlegend=True,
    ))
    fig_fc.update_layout(
        **PLOTLY_TEMPLATE, height=400,
        title=dict(text=f"NDVI Forecast  |  R²={r2:.3f}  RMSE={rmse:.4f}",
                   font=dict(color="#5dba4f", size=14)),
        xaxis_title="Date", yaxis_title="NDVI",
        legend=dict(font=dict(color="#c8d8c4")),
        margin=dict(l=0, r=0, t=50, b=0),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    # Mann-Kendall result
    st.markdown('<div class="section-header">Mann-Kendall Trend Test (NDVI)</div>', unsafe_allow_html=True)
    mk_col1, mk_col2, mk_col3, mk_col4 = st.columns(4)
    mk_col1.metric("Trend",    mk["trend"].split()[0])
    mk_col2.metric("S statistic", mk["S"])
    mk_col3.metric("Z score",  mk["Z"])
    mk_col4.metric("p-value",  mk["p_value"])

    interp = ("🟢 Statistically significant **increasing** trend — vegetation is recovering or growing."
              if mk["Z"] > 1.96 else
              "🔴 Statistically significant **decreasing** trend — possible deforestation or degradation."
              if mk["Z"] < -1.96 else
              "🟡 No statistically significant trend detected in the observed period.")
    st.markdown(f'<div class="info-box">{interp}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 4 — MULTI-INDEX
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Multi-Index Spatial Analysis</div>', unsafe_allow_html=True)

    # Generate companion indices from NDVI
    rng2 = np.random.default_rng(99)

    def derive_index(ndvi, scale, offset, noise_std):
        return np.clip(ndvi * scale + offset + rng2.normal(0, noise_std, ndvi.shape), -1, 1)

    evi_after  = derive_index(ndvi_after, 0.85, -0.05, 0.04)
    savi_after = derive_index(ndvi_after, 0.90,  0.02, 0.03)
    ndwi_after = derive_index(ndvi_after, 0.40, -0.10, 0.05)
    nbr_after  = derive_index(ndvi_after, 0.88, -0.02, 0.03)
    dnbr       = nbr_after - derive_index(ndvi_before, 0.88, -0.02, 0.03)

    indices = {
        "NDVI": (ndvi_after, NDVI_CMAP, (-0.1, 0.8), "Vegetation Density"),
        "EVI":  (evi_after,  "YlGn",    (-0.1, 0.7), "Enhanced Vegetation"),
        "SAVI": (savi_after, "RdYlGn",  (-0.1, 0.7), "Soil-Adj Vegetation"),
        "NDWI": (ndwi_after, "Blues",   (-0.3, 0.5), "Water Content"),
        "NBR":  (nbr_after,  "RdYlBu",  (-0.1, 0.7), "Burn Ratio"),
    }

    fig_mi, axes_mi = plt.subplots(1, 5, figsize=(20, 4), facecolor="#0d1117")
    for ax, (name, (arr, cmap, vrange, desc)) in zip(axes_mi, indices.items()):
        im = ax.imshow(arr, cmap=cmap, vmin=vrange[0], vmax=vrange[1], interpolation="bilinear")
        ax.set_title(f"{name}\n{desc}", color="#5dba4f", fontsize=9, fontweight="bold")
        ax.axis("off")
        ax.set_facecolor("#0d1117")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(pad=0.3)
    st.pyplot(fig_mi, use_container_width=True)
    plt.close(fig_mi)

    # dNBR burn severity
    st.markdown('<div class="section-header">dNBR Burn Severity Map</div>', unsafe_allow_html=True)
    fig_dnbr, ax_dnbr = plt.subplots(1, 1, figsize=(8, 4), facecolor="#0d1117")
    dnbr_cmap = mcolors.LinearSegmentedColormap.from_list(
        "dnbr", ["#27ae60","#f9e79f","#e67e22","#c0392b","#7b241c"]
    )
    im_dnbr = ax_dnbr.imshow(dnbr, cmap=dnbr_cmap, vmin=-0.5, vmax=0.5, interpolation="bilinear")
    ax_dnbr.set_title("Differenced NBR (dNBR) — Burn / Disturbance Severity",
                       color="#5dba4f", fontweight="bold")
    ax_dnbr.axis("off")
    plt.colorbar(im_dnbr, ax=ax_dnbr, fraction=0.02, pad=0.02,
                 label="dNBR").ax.yaxis.set_tick_params(color="#c8d8c4")
    plt.tight_layout()
    st.pyplot(fig_dnbr, use_container_width=True)
    plt.close(fig_dnbr)

    # Severity classes
    sev_labels = ["Enhanced Regrowth", "Unburned", "Low Severity", "Moderate Severity", "High Severity"]
    sev_thres  = [-0.5, -0.1, 0.1, 0.27, 0.44, 0.5]
    sev_counts = [((dnbr >= sev_thres[i]) & (dnbr < sev_thres[i+1])).sum() / dnbr.size * 100
                  for i in range(len(sev_labels))]

    fig_sev = go.Figure(go.Bar(
        x=sev_labels, y=[round(v, 1) for v in sev_counts],
        marker_color=["#27ae60","#a8d5a2","#f9e79f","#e67e22","#c0392b"],
        text=[f"{v:.1f}%" for v in sev_counts], textposition="outside",
        textfont=dict(color="#c8d8c4"),
    ))
    fig_sev.update_layout(
        **PLOTLY_TEMPLATE, height=300,
        title=dict(text="Burn Severity Distribution (%)", font=dict(color="#5dba4f", size=13)),
        xaxis_title="Severity Class", yaxis_title="Area (%)",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig_sev, use_container_width=True)

    # Correlation matrix
    st.markdown('<div class="section-header">Index Correlation Matrix</div>', unsafe_allow_html=True)
    idx_flat = pd.DataFrame({
        "NDVI": ndvi_after.flatten(),
        "EVI":  evi_after.flatten(),
        "SAVI": savi_after.flatten(),
        "NDWI": ndwi_after.flatten(),
        "NBR":  nbr_after.flatten(),
    })
    corr = idx_flat.corr()
    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdYlGn", zmin=-1, zmax=1,
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(color="#ffffff", size=12),
        colorbar=dict(tickfont=dict(color="#c8d8c4")),
    ))
    fig_corr.update_layout(
        **PLOTLY_TEMPLATE, height=320,
        title=dict(text="Index Correlation Matrix", font=dict(color="#5dba4f", size=13)),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig_corr, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 5 — STATISTICAL REPORT
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Full Statistical Report</div>', unsafe_allow_html=True)

    # Descriptive stats table
    stats_rows = []
    for period, arr in [("Before", ndvi_before), ("After", ndvi_after), ("Difference", diff)]:
        stats_rows.append({
            "Period":  period,
            "Mean":    round(float(arr.mean()), 4),
            "Std Dev": round(float(arr.std()), 4),
            "Min":     round(float(arr.min()), 4),
            "Max":     round(float(arr.max()), 4),
            "Median":  round(float(np.median(arr)), 4),
            "P25":     round(float(np.percentile(arr, 25)), 4),
            "P75":     round(float(np.percentile(arr, 75)), 4),
        })
    df_stats = pd.DataFrame(stats_rows)
    st.dataframe(df_stats, use_container_width=True, hide_index=True)

    # Time-series stats
    st.markdown('<div class="section-header">Time Series Statistics</div>', unsafe_allow_html=True)
    ts_stats = ts.drop(columns="Date").describe().T.round(4)
    st.dataframe(ts_stats, use_container_width=True)

    # Interpretation
    st.markdown('<div class="section-header">Auto-Interpretation</div>', unsafe_allow_html=True)

    ndvi_mean_before = float(ndvi_before.mean())
    ndvi_mean_after  = float(ndvi_after.mean())
    ndvi_change_pct  = (ndvi_mean_after - ndvi_mean_before) / abs(ndvi_mean_before) * 100 if ndvi_mean_before != 0 else 0

    interp_parts = []
    interp_parts.append(f"**Study area:** {lat:.4f}°N, {lon:.4f}°E — {area_km2:.0f} km² over {(after_date - before_date).days} days.")
    interp_parts.append(f"**NDVI change:** Mean NDVI shifted from {ndvi_mean_before:.3f} to {ndvi_mean_after:.3f} ({ndvi_change_pct:+.1f}%).")
    interp_parts.append(f"**Forest cover:** {cover_before:.0f} ha → {cover_after:.0f} ha ({delta_cover:+.0f} ha, {delta_cover/cover_before*100 if cover_before>0 else 0:+.1f}%).")
    interp_parts.append(f"**Trend:** {mk['trend']} (Z={mk['Z']}, p={mk['p_value']}).")
    if ndvi_change_pct < -5:
        interp_parts.append("⚠️ **Alert:** Significant vegetation loss detected. Deforestation, drought stress, or land-use change may be responsible.")
    elif ndvi_change_pct > 5:
        interp_parts.append("✅ **Positive signal:** Vegetation density has improved — possible reforestation or favourable rainfall.")
    else:
        interp_parts.append("ℹ️ **Stable:** Vegetation cover is relatively stable with minor fluctuations.")

    box_cls = "alert-box" if ndvi_change_pct < -5 else "info-box"
    st.markdown(f'<div class="{box_cls}">' + "<br>".join(interp_parts) + "</div>", unsafe_allow_html=True)

    # Download
    st.markdown('<div class="section-header">Export Data</div>', unsafe_allow_html=True)
    col_dl1, col_dl2, col_dl3 = st.columns(3)

    csv_ts = ts.to_csv(index=False).encode()
    col_dl1.download_button("⬇ Time Series CSV", csv_ts, "time_series.csv", "text/csv")

    csv_stats = df_stats.to_csv(index=False).encode()
    col_dl2.download_button("⬇ NDVI Stats CSV", csv_stats, "ndvi_stats.csv", "text/csv")

    csv_summary = df_summary.to_csv(index=False).encode()
    col_dl3.download_button("⬇ Cover Change CSV", csv_summary, "cover_change.csv", "text/csv")

    # Raw NDVI grid (before & after)
    st.markdown("#### Raw NDVI Grids (first 10×10 pixels)")
    c1r, c2r = st.columns(2)
    with c1r:
        st.caption(f"Before — {before_date}")
        st.dataframe(pd.DataFrame(ndvi_before[:10, :10]).round(3), use_container_width=True)
    with c2r:
        st.caption(f"After — {after_date}")
        st.dataframe(pd.DataFrame(ndvi_after[:10, :10]).round(3), use_container_width=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#4a6a44;font-size:0.8rem;'>"
    "🌲 Forest Vegetation Analysis Dashboard · Powered by Streamlit · "
    "Data: Synthetic (swap with Sentinel-2 / GEE for production)"
    "</div>",
    unsafe_allow_html=True
)
