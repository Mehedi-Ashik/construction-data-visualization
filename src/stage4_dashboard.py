"""
stage4_dashboard.py
Stage 4: Interactive Dashboard and Storytelling (Streamlit + Plotly)
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14 - Construction Site Safety & Cost Visualizer

Features
  - GUB green + construction-site theme, animated background, hero banner, status ticker
  - Sidebar filters : date range, contractor selector, zone selector,
                      hazard alert threshold slider, budget overrun threshold slider
  - Auto-generated data story + KPI cards
  - Safety alert cards per zone and budget alert cards per contractor
  - Tabs : Safety | Cost | Equipment & Schedule | Data |
           Time-lapse & Forecast | About & Methodology
  - Zone risk gauges, animated hazard time-lapse, 14-day forecast, anomaly detection
  - Synchronized hover tooltips (unified x-axis hover on all time series)

Run:  python -m streamlit run src/stage4_dashboard.py      (run stage1 first)
Assets (optional): assets/gub_logo.svg (or .png) and assets/campus.jpg
"""
import base64
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config as cfg

# ----------------------------------------------------------------------
# Page setup and constants (Okabe-Ito colour-blind safe palette)
# ----------------------------------------------------------------------
st.set_page_config(page_title="Construction Safety & Cost Dashboard",
                   page_icon="🏗️", layout="wide")

ZONE_ORDER = list(cfg.ZONES.keys())
CONTRACTOR_ORDER = list(cfg.CONTRACTORS.keys())
SEV_ORDER = ["Near-miss", "Minor", "Major", "Critical"]
RED, AMBER, GREEN, GREY = "#D55E00", "#E69F00", "#009E73", "#888888"
SEV_COLORS = {"Near-miss": "#56B4E9", "Minor": "#E69F00", "Major": "#D55E00", "Critical": "#CC79A7"}
CONTRACTOR_COLORS = dict(zip(CONTRACTOR_ORDER, ["#0072B2", "#D55E00", "#009E73", "#E69F00"]))

# Brand palette: GUB green + construction-site accents
SOFT_GREEN = "#7FD1A0"
LINE_LIGHT = "#EEF3EE"   # reference lines (visible on the dark theme)
# Okabe-Ito colours without blue, used for the zones
ZONE_COLORS = ["#009E73", "#E69F00", "#D55E00", "#CC79A7", "#F0E442", "#999999"]

# Sequential colour scale for hazard: light yellow (low) -> dark red (high)
HAZARD_SCALE = "YlOrRd"


ASSETS = cfg.BASE_DIR / "assets"
_MIME = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
         ".jpeg": "image/jpeg", ".webp": "image/webp"}


def asset_uri(*names: str) -> str:
    """First existing file from `names` inside assets/, as an inline data URI ('' if none)."""
    for n in names:
        f = ASSETS / n
        if f.exists():
            return f"data:{_MIME[f.suffix.lower()]};base64," + base64.b64encode(f.read_bytes()).decode()
    return ""


def md_bold(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


# ----------------------------------------------------------------------
# Global styling: animated background, hero, ticker, cards
# ----------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Animated dark-green gradient + blueprint grid */
.stApp {
  background: linear-gradient(-45deg, #0c1411, #0f1b16, #12211a, #0d1613);
  background-size: 400% 400%;
  animation: bgShift 28s ease infinite;
}
.stApp::before {
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(255,255,255,.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.03) 1px, transparent 1px);
  background-size: 48px 48px;
}
@keyframes bgShift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }

/* Floating construction shapes (green and safety yellow) */
.bg-shapes { position: fixed; inset: 0; overflow: hidden; pointer-events: none; z-index: 0; }
.bg-shapes span {
  position: absolute; bottom: -120px; display: block;
  border: 1px solid rgba(31,160,90,.35); background: rgba(31,160,90,.06);
  animation: floatUp linear infinite;
}
.bg-shapes span:nth-child(3n) { border-color: rgba(242,183,5,.30); background: rgba(242,183,5,.05); }
.bg-shapes span:nth-child(1){left:6%;  width:50px;height:50px;animation-duration:26s;animation-delay:0s}
.bg-shapes span:nth-child(2){left:18%; width:90px;height:90px;animation-duration:34s;animation-delay:4s;border-radius:50%}
.bg-shapes span:nth-child(3){left:32%; width:36px;height:36px;animation-duration:22s;animation-delay:8s}
.bg-shapes span:nth-child(4){left:46%; width:70px;height:70px;animation-duration:30s;animation-delay:2s}
.bg-shapes span:nth-child(5){left:60%; width:110px;height:110px;animation-duration:40s;animation-delay:10s;border-radius:50%}
.bg-shapes span:nth-child(6){left:72%; width:44px;height:44px;animation-duration:24s;animation-delay:6s}
.bg-shapes span:nth-child(7){left:84%; width:80px;height:80px;animation-duration:32s;animation-delay:1s}
.bg-shapes span:nth-child(8){left:94%; width:56px;height:56px;animation-duration:28s;animation-delay:12s;border-radius:50%}
@keyframes floatUp { from{transform:translateY(0) rotate(0deg);opacity:0} 15%{opacity:1} to{transform:translateY(-120vh) rotate(360deg);opacity:0} }

.block-container { position: relative; z-index: 1; padding-top: 2rem; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

/* Sidebar */
section[data-testid="stSidebar"] {
  background: rgba(9,15,12,.92); backdrop-filter: blur(10px);
  border-right: 1px solid rgba(255,255,255,.08);
}

/* Hero: campus photo banner with caution-tape edge */
.hero {
  position: relative; overflow: hidden; display: flex; align-items: center; gap: 28px;
  min-height: 250px; padding: 38px 34px 28px 34px; border-radius: 18px; margin-bottom: 18px;
  background: linear-gradient(120deg, rgba(31,160,90,.28), rgba(255,255,255,.03));
  background-size: cover; background-position: center 78%;
  border: 1px solid rgba(255,255,255,.12); box-shadow: 0 10px 40px rgba(0,0,0,.45);
}
.hero::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 8px;
  background: repeating-linear-gradient(45deg, #F2B705 0 14px, #161a17 14px 28px);
}
.logo-badge { background: #fff; border-radius: 14px; padding: 12px 20px; flex-shrink: 0;
  display: flex; align-items: center; box-shadow: 0 8px 24px rgba(0,0,0,.4); }
.logo-badge img { height: 78px; width: auto; display: block; }
.hero-logo-fallback { font-size: 3.4rem; flex-shrink: 0; }
.hero-badge { display:inline-block; font-size:.72rem; font-weight:800; letter-spacing:1.5px;
  padding:4px 12px; border-radius:999px; background:rgba(0,0,0,.35); color:#F2B705;
  border:1px solid rgba(242,183,5,.45); }
.hero h1 { margin:10px 0 0 0; font-size:2.3rem; font-weight:800; padding:0; line-height:1.15;
  color:#fff; text-shadow: 0 2px 14px rgba(0,0,0,.55); }
.hero-sub { font-size:1.15rem; margin:4px 0 8px 0; color:#7FD1A0; font-weight:700;
  text-shadow: 0 2px 10px rgba(0,0,0,.6); }
.hero-meta { font-size:.85rem; color:#E3EAE5; opacity:.85; text-shadow: 0 1px 8px rgba(0,0,0,.6); }
@media (max-width: 760px) { .hero { flex-direction: column; align-items: flex-start; } }

/* Ticker */
.ticker { overflow:hidden; white-space:nowrap; border-radius:999px; margin-bottom:18px;
  background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08); padding:8px 0; }
.tk-track { display:inline-block; animation: tk 45s linear infinite; }
.ticker:hover .tk-track { animation-play-state: paused; }
.tk-item { margin: 0 34px; font-size:.9rem; }
.tk-item em { font-style:normal; font-weight:800; margin-left:4px; }
@keyframes tk { from{transform:translateX(0)} to{transform:translateX(-50%)} }

/* Data story box */
.story { background: rgba(31,160,90,.09); border: 1px solid rgba(31,160,90,.35);
  border-left: 6px solid #F2B705; border-radius: 12px; padding: 14px 22px; margin-bottom: 18px; }
.story-title { color: #F2B705; font-weight: 800; letter-spacing: .5px; }
.story ul { margin: 8px 0 0 0; padding-left: 20px; }
.story li { margin: 5px 0; color: #EEF3EE; }
.story b { color: #F2B705; }

/* Filter chips in the sidebar (force the brand green) */
span[data-baseweb="tag"] { background-color: #1FA05A !important; }
span[data-baseweb="tag"] span { color: #ffffff !important; }

/* KPI cards */
div[data-testid="stMetric"] {
  background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.09);
  border-radius: 14px; padding: 14px 16px; box-shadow: 0 6px 24px rgba(0,0,0,.25);
  transition: transform .2s ease, border-color .2s ease;
}
div[data-testid="stMetric"]:hover { transform: translateY(-4px); border-color: rgba(31,160,90,.8); }

/* Alert cards */
.acard { background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.08);
  padding: 12px 16px; border-radius: 12px; margin-bottom: 12px; transition: transform .2s ease; }
.acard:hover { transform: translateY(-3px); }
.acard-title { font-weight: 700; }
.acard-status { font-weight: 800; letter-spacing: .6px; }
.acard-body { font-size: .85rem; opacity: .9; }

/* Tabs */
button[data-baseweb="tab"] { font-weight: 600; font-size: 1rem; }

/* Compact sizing */
h4 { font-size: 1.1rem !important; }
h3 { font-size: 1.35rem !important; }
div[data-testid="stMetricValue"] { font-size: 1.7rem !important; }
div[data-testid="stMetricLabel"] p { font-size: .85rem; }
/* Solid top bar so Share/menu never overlaps the content */
header[data-testid="stHeader"] { background: rgba(12,20,17,.92) !important; backdrop-filter: blur(8px); }

/* Accessibility: motion off for users who prefer it */
@media (prefers-reduced-motion: reduce) {
  .stApp, .bg-shapes span, .tk-track { animation: none !important; }
}
</style>
<div class="bg-shapes"><span></span><span></span><span></span><span></span>
<span></span><span></span><span></span><span></span></div>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Data loading (cached)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Loading cleaned data...")
def load_data():
    p = cfg.PROCESSED_DIR
    sensors = pd.read_csv(
        p / "sensor_logs_clean.csv", parse_dates=["timestamp", "date"],
        usecols=["timestamp", "date", "zone", "hour", "noise_db", "dust_pm25",
                 "vibration_mm_s", "rain_mm", "active_workers", "hazard_index"])
    gps = pd.read_csv(p / "worker_gps_clean.csv", parse_dates=["date"],
                      usecols=["date", "contractor", "assigned_zone", "x_m", "y_m"])
    budget = pd.read_csv(p / "daily_budget_clean.csv", parse_dates=["date"],
                         usecols=["date", "contractor", "category", "planned_cost_bdt",
                                  "actual_cost_bdt", "cost_variance_pct"])
    equipment = pd.read_csv(p / "equipment_usage_clean.csv", parse_dates=["date"],
                            usecols=["date", "equipment", "hours_used", "idle_hours",
                                     "breakdown_hours", "utilization_pct", "fuel_liters"])
    incidents = pd.read_csv(p / "incidents_clean.csv", parse_dates=["timestamp", "date"])
    tasks = pd.read_csv(p / "milestone_tasks_clean.csv",
                        parse_dates=["planned_start", "planned_end", "actual_start", "actual_end"])
    master = pd.read_csv(p / "cleaned_data.csv", parse_dates=["date"])
    return sensors, gps, budget, equipment, incidents, tasks, master


def card(title: str, status: str, body: str, color: str) -> str:
    """HTML alert card. Status is always written as text (not colour alone)."""
    return (f'<div class="acard" style="border-left:6px solid {color}">'
            f'<div class="acard-title">{title}</div>'
            f'<div class="acard-status" style="color:{color}">{status}</div>'
            f'<div class="acard-body">{body}</div></div>')


try:
    sensors, gps, budget, equipment, incidents, tasks, master = load_data()
except FileNotFoundError:
    st.error("Cleaned data not found. Run `python src/stage1_preprocessing.py` first.")
    st.stop()

# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------
st.sidebar.header("Filters")
dmin, dmax = master["date"].min().date(), master["date"].max().date()
dates = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
if not (isinstance(dates, (tuple, list)) and len(dates) == 2):
    st.info("Select both a start date and an end date in the sidebar.")
    st.stop()
d0, d1 = pd.Timestamp(dates[0]), pd.Timestamp(dates[1])

contractors = st.sidebar.multiselect("Contractors", CONTRACTOR_ORDER, default=CONTRACTOR_ORDER)
zones = st.sidebar.multiselect("Site zones", ZONE_ORDER, default=ZONE_ORDER)
st.sidebar.markdown("---")
hazard_thr = st.sidebar.slider("Hazard alert threshold (index)", 0.40, 0.90,
                               float(cfg.HAZARD_ALERT_THRESHOLD), 0.01)
budget_thr = st.sidebar.slider("Budget overrun threshold (%)", 0, 40, 12)
show_workers = st.sidebar.checkbox("Show worker positions on site map", value=True)
st.sidebar.caption("Contractor filter applies to cost, incidents, tasks and worker GPS. "
                   "Sensor and equipment data are site-wide, so they follow zone and date only.")

if not contractors or not zones:
    st.warning("Select at least one contractor and one zone.")
    st.stop()

# ----------------------------------------------------------------------
# Apply filters
# ----------------------------------------------------------------------
def in_dates(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["date"].between(d0, d1)]


S = in_dates(sensors)
S = S[S["zone"].isin(zones)].copy()
S["alert"] = S["hazard_index"] >= hazard_thr
G = in_dates(gps)
G = G[G["contractor"].isin(contractors) & G["assigned_zone"].isin(zones)]
B = in_dates(budget)
B = B[B["contractor"].isin(contractors)]
E = in_dates(equipment)
I = in_dates(incidents)
I = I[I["contractor"].isin(contractors) & I["zone"].isin(zones)]
T = tasks[tasks["contractor"].isin(contractors) & tasks["zone"].isin(zones)
          & (tasks["planned_start"] <= d1) & (tasks["actual_end"] >= d0)]
M = in_dates(master)

if S.empty or B.empty:
    st.warning("No data for this selection. Widen the date range.")
    st.stop()

# daily cost per contractor
D = (B.groupby(["date", "contractor"])
       .agg(planned=("planned_cost_bdt", "sum"), actual=("actual_cost_bdt", "sum"))
       .reset_index().sort_values(["contractor", "date"]))
D["variance_pct"] = (D["actual"] / D["planned"] - 1) * 100


def pct_over(df: pd.DataFrame) -> float:
    return (df["actual_cost_bdt"].sum() / df["planned_cost_bdt"].sum() - 1) * 100 if len(df) else 0.0


# ----------------------------------------------------------------------
# Hero, ticker, data story, KPIs
# ----------------------------------------------------------------------
_logo_uri = asset_uri("gub_logo.svg", "gub_logo.png")
_campus_uri = asset_uri("campus.jpg", "campus.jpeg", "campus.webp")
_hero_style = (
    "background-image: linear-gradient(90deg, rgba(7,20,13,.96) 0%, rgba(7,20,13,.88) 42%, "
    f"rgba(7,20,13,.30) 100%), url('{_campus_uri}');" if _campus_uri else "")
_logo_block = (f'<div class="logo-badge"><img src="{_logo_uri}" alt="Green University of Bangladesh"></div>'
               if _logo_uri else '<div class="hero-logo-fallback">🏗️</div>')
st.markdown(f"""
<div class="hero" style="{_hero_style}">
  {_logo_block}
  <div>
    <span class="hero-badge">PROJECT 14 · DATA VISUALIZATION LAB</span>
    <h1>{cfg.SITE_NAME}</h1>
    <div class="hero-sub">Safety &amp; Cost Intelligence Dashboard</div>
    <div class="hero-meta">Green University of Bangladesh · ADS 0613-216 · Roll {cfg.ROLL_NUMBER} · {d0:%d %b %Y} → {d1:%d %b %Y}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Scrolling status ticker (built from the filtered data)
_rec = S[S["date"] > d1 - pd.Timedelta(days=7)].groupby("zone")["hazard_index"].quantile(0.95)
_items = []
for _z, _v in _rec.items():
    _tag = "ALERT" if _v >= hazard_thr else "WATCH" if _v >= 0.9 * hazard_thr else "SAFE"
    _col = RED if _tag == "ALERT" else AMBER if _tag == "WATCH" else GREEN
    _items.append(f'<span class="tk-item"><b>{_z}</b> hazard p95 {_v:.2f} '
                  f'<em style="color:{_col}">{_tag}</em></span>')
_items.append(f'<span class="tk-item"><b>Cost vs plan</b> {pct_over(B):+.1f}%</span>')
_items.append(f'<span class="tk-item"><b>Incidents</b> {len(I)}</span>')
st.markdown(f'<div class="ticker"><div class="tk-track">{"".join(_items) * 2}</div></div>',
            unsafe_allow_html=True)

story = []
if len(I):
    top_zone = I["zone"].value_counts()
    story.append(f"**{top_zone.index[0]}** has the most incidents in this period ({top_zone.iloc[0]} of {len(I)}), "
                 f"and the highest mean hazard is in **{S.groupby('zone')['hazard_index'].mean().idxmax()}**.")
by_c = B.groupby("contractor").apply(pct_over, include_groups=False).sort_values(ascending=False)
story.append(f"**{by_c.index[0]}** has the largest cost overrun ({by_c.iloc[0]:.1f}% above plan), "
             f"while **{by_c.index[-1]}** is the most cost-controlled ({by_c.iloc[-1]:.1f}%).")
if len(T):
    dl = T.groupby("milestone")["delay_days"].mean().sort_values(ascending=False)
    story.append(f"**{dl.index[0]}** is the most delayed milestone (average {dl.iloc[0]:.1f} days late).")
story.append("Use the sidebar to change the period, contractors, zones and alert thresholds. "
             "Every chart and card updates together.")
_story_li = "".join(f"<li>{md_bold(t)}</li>" for t in story)
st.markdown(f'<div class="story"><div class="story-title">DATA STORY</div><ul>{_story_li}</ul></div>',
            unsafe_allow_html=True)

k = st.columns(6)
k[0].metric("Incidents", f"{len(I)}")
k[1].metric("Major + Critical", f"{int(I['severity'].isin(['Major', 'Critical']).sum())}")
k[2].metric("Hazard alert zone-hours", f"{int(S['alert'].sum()):,}")
k[3].metric("Mean hazard index", f"{S['hazard_index'].mean():.3f}")
k[4].metric("Cost vs plan", f"{pct_over(B):+.1f}%",
            f"{(B['actual_cost_bdt'].sum() - B['planned_cost_bdt'].sum()) / 1e6:+.1f} M BDT",
            delta_color="inverse")
k[5].metric("Avg task delay", f"{T['delay_days'].mean():.1f} d" if len(T) else "n/a")

# ----------------------------------------------------------------------
# Alert cards
# ----------------------------------------------------------------------
st.subheader("Safety alerts by zone")
st.caption(f"Status uses the 95th-percentile hazard index of the last 7 days in the selected range "
           f"(ALERT >= {hazard_thr:.2f}, WATCH >= {0.9 * hazard_thr:.2f}).")
recent = S[S["date"] > d1 - pd.Timedelta(days=7)]
p95 = recent.groupby("zone")["hazard_index"].quantile(0.95)
zone_stats = S.groupby("zone").agg(avg=("hazard_index", "mean"), alert=("alert", "mean"))
zone_inc = I.groupby("zone").size()

cols = st.columns(3)
for i, z in enumerate([z for z in ZONE_ORDER if z in zones]):
    p = p95.get(z, np.nan)
    if np.isnan(p):
        status, color = "NO DATA", GREY
    elif p >= hazard_thr:
        status, color = "ALERT", RED
    elif p >= 0.9 * hazard_thr:
        status, color = "WATCH", AMBER
    else:
        status, color = "SAFE", GREEN
    body = (f"Peak-hour hazard (p95, last 7 days): {p:.2f}<br>"
            f"Alert hours in range: {zone_stats.loc[z, 'alert'] * 100:.1f}%<br>"
            f"Incidents in range: {int(zone_inc.get(z, 0))}")
    with cols[i % 3]:
        st.markdown(card(z, status, body, color), unsafe_allow_html=True)

st.subheader("Budget alerts by contractor")
st.caption(f"OVER BUDGET when total overrun >= {budget_thr}% (WATCH from {0.75 * budget_thr:.0f}%).")
cols = st.columns(len(contractors))
for i, c in enumerate([c for c in CONTRACTOR_ORDER if c in contractors]):
    sub = B[B["contractor"] == c]
    over = pct_over(sub)
    days_over = int((D[D["contractor"] == c]["variance_pct"] > budget_thr).sum())
    if over >= budget_thr:
        status, color = "OVER BUDGET", RED
    elif over >= 0.75 * budget_thr:
        status, color = "WATCH", AMBER
    else:
        status, color = "WITHIN LIMIT", GREEN
    body = (f"Total overrun: {over:+.1f}%<br>"
            f"Overrun amount: {(sub['actual_cost_bdt'].sum() - sub['planned_cost_bdt'].sum()) / 1e6:+.2f} M BDT<br>"
            f"Days above {budget_thr}%: {days_over}")
    with cols[i]:
        st.markdown(card(c, status, body, color), unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab_safety, tab_cost, tab_equip, tab_data, tab_forecast, tab_about = st.tabs(
    ["Safety", "Cost", "Equipment & Schedule", "Data",
     "Time-lapse & Forecast", "About & Methodology"])

# ======================= SAFETY =======================
with tab_safety:
    # ---- Zone risk gauges
    st.markdown("#### Zone risk gauges (p95 hazard, last 7 days)")
    gz = [z for z in ZONE_ORDER if z in zones]
    for r in range(0, len(gz), 6):
        chunk = gz[r:r + 6]
        for col, z in zip(st.columns(6), chunk):
            v = float(np.nan_to_num(p95.get(z, np.nan)))
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=v,
                number={"valueformat": ".2f", "font": {"size": 24}},
                title={"text": z, "font": {"size": 12}},
                gauge={"axis": {"range": [0, 1], "tickvals": [0, 0.5, 1],
                                "tickfont": {"size": 9}},
                       "bar": {"color": LINE_LIGHT, "thickness": 0.35},
                       "steps": [{"range": [0, 0.9 * hazard_thr], "color": GREEN},
                                 {"range": [0.9 * hazard_thr, hazard_thr], "color": AMBER},
                                 {"range": [hazard_thr, 1], "color": RED}],
                       "threshold": {"line": {"color": "white", "width": 3}, "value": hazard_thr}}))
            g.update_layout(height=150, margin=dict(l=14, r=14, t=38, b=4))
            col.plotly_chart(g, width="stretch", key=f"gauge_{z}")

    left, right = st.columns([1.1, 1])

    with left:
        st.markdown("#### Site hazard map")
        z_stats = S.groupby("zone").agg(hazard=("hazard_index", "mean"), alert=("alert", "mean"))
        z_stats["incidents"] = I.groupby("zone").size()
        z_stats = z_stats.reindex(ZONE_ORDER)
        z_stats["incidents"] = z_stats["incidents"].fillna(0).astype(int)

        xs = np.arange(1, cfg.SITE_WIDTH_M, 2.0)
        ys = np.arange(1, cfg.SITE_LENGTH_M, 2.0)
        zmat = np.full((len(ys), len(xs)), np.nan)
        text = np.full((len(ys), len(xs)), "", dtype=object)
        for zone, b in cfg.ZONES.items():
            h = z_stats.loc[zone, "hazard"]
            if np.isnan(h):
                continue
            xm = (xs >= b["x0"]) & (xs < b["x1"])
            ym = (ys >= b["y0"]) & (ys < b["y1"])
            zmat[np.ix_(ym, xm)] = h
            text[np.ix_(ym, xm)] = (f"<b>{zone}</b><br>Mean hazard: {h:.3f}<br>"
                                    f"Alert hours: {z_stats.loc[zone, 'alert'] * 100:.1f}%<br>"
                                    f"Incidents: {z_stats.loc[zone, 'incidents']}")
        fig = go.Figure(go.Heatmap(x=xs, y=ys, z=zmat, text=text, colorscale=HAZARD_SCALE,
                                   hovertemplate="%{text}<extra></extra>",
                                   colorbar=dict(title="Mean hazard"), xgap=0, ygap=0))
        for zone, b in cfg.ZONES.items():
            if zone in zones:
                fig.add_annotation(x=(b["x0"] + b["x1"]) / 2, y=(b["y0"] + b["y1"]) / 2,
                                   text=f"<b>{zone.split('-')[0]}</b><br>{z_stats.loc[zone, 'hazard']:.2f}",
                                   showarrow=False, font=dict(color="white", size=13),
                                   bgcolor="rgba(0,0,0,0.55)")
        if show_workers and len(G):
            Gs = G.sample(min(len(G), 2500), random_state=cfg.SEED)
            for c in CONTRACTOR_ORDER:
                g = Gs[Gs["contractor"] == c]
                if len(g):
                    fig.add_trace(go.Scatter(x=g["x_m"], y=g["y_m"], mode="markers", name=c,
                                             marker=dict(size=3, color=CONTRACTOR_COLORS[c], opacity=0.55),
                                             hovertemplate=f"{c}<extra></extra>"))
        fig.update_xaxes(range=[0, cfg.SITE_WIDTH_M], title="x (m)", constrain="domain")
        fig.update_yaxes(range=[0, cfg.SITE_LENGTH_M], title="y (m)",
                         scaleanchor="x", scaleratio=1, constrain="domain")
        fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

    with right:
        st.markdown("#### Hazard by zone and hour of day")
        piv = (S.pivot_table(index="zone", columns="hour", values="hazard_index", aggfunc="mean")
                 .reindex([z for z in ZONE_ORDER if z in zones]))
        fig = px.imshow(piv, aspect="auto", color_continuous_scale=HAZARD_SCALE,
                        labels=dict(x="Hour of day", y="Zone", color="Hazard"))
        fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Hazard index and rainfall over time")
    daily = S.groupby("date").agg(hazard=("hazard_index", "mean"), peak=("hazard_index", "max")).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=M["date"], y=M["rain_mm"], name="Rainfall (mm)",
                marker_color="rgba(0,114,178,0.35)", secondary_y=True)
    fig.add_scatter(x=daily["date"], y=daily["hazard"], name="Mean hazard",
                    line=dict(color=RED, width=2.5), secondary_y=False)
    fig.add_scatter(x=daily["date"], y=daily["peak"], name="Peak hazard",
                    line=dict(color="#AAAAAA", width=1, dash="dot"), secondary_y=False)
    fig.add_scatter(x=daily["date"], y=[hazard_thr] * len(daily), name="Alert threshold",
                    line=dict(color=LINE_LIGHT, width=1.5, dash="dash"), secondary_y=False)
    max_rain = float(M["rain_mm"].max()) if len(M) else 1.0
    fig.update_yaxes(title_text="Hazard index", secondary_y=False)
    fig.update_yaxes(title_text="Rainfall (mm)", secondary_y=True, showgrid=False,
                     range=[max(max_rain * 3, 1), 0])
    fig.update_layout(height=380, hovermode="x unified", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("#### Incidents by zone and severity")
        if len(I):
            cnt = I.groupby(["zone", "severity"]).size().reset_index(name="count")
            fig = px.bar(cnt, x="zone", y="count", color="severity",
                         category_orders={"severity": SEV_ORDER,
                                          "zone": [z for z in ZONE_ORDER if z in zones]},
                         color_discrete_map=SEV_COLORS)
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No incidents in this selection.")
    with c2:
        st.markdown("#### Latest incidents")
        if len(I):
            st.dataframe(I.sort_values("timestamp", ascending=False)[
                ["incident_id", "timestamp", "zone", "contractor", "incident_type",
                 "severity", "injured_workers"]].head(12), width="stretch", hide_index=True)

# ======================= COST =======================
with tab_cost:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Cumulative cost overrun by contractor")
        Dc = D.copy()
        Dc["cum_overrun_m"] = Dc.groupby("contractor").apply(
            lambda g: ((g["actual"] - g["planned"]).cumsum() / 1e6), include_groups=False
        ).reset_index(level=0, drop=True)
        fig = px.line(Dc, x="date", y="cum_overrun_m", color="contractor",
                      color_discrete_map=CONTRACTOR_COLORS,
                      labels={"cum_overrun_m": "Cumulative overrun (M BDT)", "date": ""})
        fig.update_layout(height=380, hovermode="x unified", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("#### Daily cost variance (7-day mean) vs threshold")
        Dv = D.copy()
        Dv["roll"] = Dv.groupby("contractor")["variance_pct"].transform(
            lambda s: s.rolling(7, min_periods=1).mean())
        fig = px.line(Dv, x="date", y="roll", color="contractor",
                      color_discrete_map=CONTRACTOR_COLORS,
                      labels={"roll": "Cost variance (%)", "date": ""})
        fig.add_hline(y=budget_thr, line_dash="dash", line_color=LINE_LIGHT,
                      annotation_text=f"Threshold {budget_thr}%")
        fig.update_layout(height=380, hovermode="x unified", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns([1.3, 1])
    with c3:
        st.markdown("#### Cost variance distribution by category")
        fig = px.box(B, x="category", y="cost_variance_pct", color="contractor",
                     color_discrete_map=CONTRACTOR_COLORS,
                     category_orders={"contractor": CONTRACTOR_ORDER},
                     labels={"cost_variance_pct": "Cost variance (%)", "category": ""})
        fig.add_hline(y=0, line_color=LINE_LIGHT, line_width=1)
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with c4:
        st.markdown("#### Contractor cost summary")
        summ = (B.groupby("contractor").agg(planned_M=("planned_cost_bdt", lambda s: s.sum() / 1e6),
                                            actual_M=("actual_cost_bdt", lambda s: s.sum() / 1e6))
                  .reset_index())
        summ["overrun_pct"] = (summ["actual_M"] / summ["planned_M"] - 1) * 100
        summ["days_over_threshold"] = summ["contractor"].map(
            D[D["variance_pct"] > budget_thr].groupby("contractor").size()).fillna(0).astype(int)
        st.dataframe(summ.round(2), width="stretch", hide_index=True)
        st.caption("Costs in million BDT.")

# ======================= EQUIPMENT & SCHEDULE =======================
with tab_equip:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Average daily equipment hours")
        eq = (E.groupby("equipment")[["hours_used", "idle_hours", "breakdown_hours"]].mean()
                .reindex(cfg.EQUIPMENT).reset_index()
                .melt(id_vars="equipment", var_name="state", value_name="hours_per_day"))
        eq["state"] = eq["state"].map({"hours_used": "Working", "idle_hours": "Idle",
                                       "breakdown_hours": "Breakdown"})
        fig = px.bar(eq, y="equipment", x="hours_per_day", color="state", orientation="h",
                     color_discrete_map={"Working": GREEN, "Idle": AMBER, "Breakdown": RED},
                     labels={"hours_per_day": "Hours per day", "equipment": ""})
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("#### Equipment utilization (7-day mean)")
        util = (E.pivot_table(index="date", columns="equipment", values="utilization_pct")
                  .rolling(7, min_periods=1).mean())
        fig = px.line(util, labels={"value": "Utilization (%)", "date": "", "variable": "Equipment"})
        fig.update_layout(height=400, hovermode="x unified", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Milestone Gantt: planned vs actual")
    if len(T):
        order = [m[0] for m in cfg.MILESTONES]
        ms = (T.groupby("milestone")
                .agg(p_start=("planned_start", "min"), p_end=("planned_end", "max"),
                     a_start=("actual_start", "min"), a_end=("actual_end", "max"),
                     delay=("delay_days", "mean"))
                .reindex(order).dropna().reset_index())
        gantt = pd.concat([ms.assign(type="Planned", start=ms["p_start"], end=ms["p_end"]),
                           ms.assign(type="Actual", start=ms["a_start"], end=ms["a_end"])])
        fig = px.timeline(gantt, x_start="start", x_end="end", y="milestone", color="type",
                          color_discrete_map={"Planned": SOFT_GREEN, "Actual": RED},
                          category_orders={"milestone": order},
                          hover_data={"delay": ":.1f"})
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_layout(barmode="group", height=430, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Average task delay by contractor")
        dl = T.groupby("contractor")["delay_days"].mean().reindex(CONTRACTOR_ORDER).dropna().reset_index()
        fig = px.bar(dl, x="contractor", y="delay_days", color="contractor",
                     color_discrete_map=CONTRACTOR_COLORS, text_auto=".1f",
                     labels={"delay_days": "Average delay (days)", "contractor": ""})
        fig.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No milestone tasks match this selection.")

# ======================= DATA =======================
with tab_data:
    st.markdown("#### Filtered data (download as CSV)")
    for label, df, fname in (("Incidents", I, "incidents_filtered.csv"),
                             ("Daily cost per contractor", D, "daily_cost_filtered.csv"),
                             ("Daily project summary", M, "daily_summary_filtered.csv")):
        with st.expander(f"{label} ({len(df):,} rows)"):
            st.dataframe(df.head(200), width="stretch", hide_index=True)
            st.download_button(f"Download {label.lower()} (CSV)",
                               df.to_csv(index=False).encode("utf-8"), fname, "text/csv",
                               key=fname)

# ======================= TIME-LAPSE, FORECAST, ANOMALY =======================
with tab_forecast:
    # ---- 1. Animated time-lapse
    st.markdown("#### Hazard time-lapse (weekly mean by zone). Press play")
    wk = S.copy()
    wk["week_start"] = wk["date"].dt.to_period("W").dt.start_time
    wk = (wk.groupby(["week_start", "zone"])["hazard_index"].mean()
            .reset_index().sort_values("week_start"))
    wk["Week of"] = wk["week_start"].dt.strftime("%d %b %Y")
    fig = px.bar(wk, x="zone", y="hazard_index", color="zone", animation_frame="Week of",
                 color_discrete_sequence=ZONE_COLORS,
                 category_orders={"zone": [z for z in ZONE_ORDER if z in zones]},
                 range_y=[0, float(wk["hazard_index"].max()) * 1.15],
                 labels={"hazard_index": "Mean hazard index", "zone": ""})
    fig.add_hline(y=hazard_thr, line_dash="dash", line_color=LINE_LIGHT,
                  annotation_text="Alert threshold")
    fig.update_layout(height=420, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    # ---- 2. Forecast
    st.markdown("#### 14-day hazard forecast")
    ser = S.groupby("date")["hazard_index"].mean().asfreq("D").interpolate()
    if len(ser) < 21:
        st.info("Select at least 21 days in the sidebar to see the forecast.")
    else:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            kw = dict(trend="add", damped_trend=True, initialization_method="estimated")
            if len(ser) >= 28:
                kw.update(seasonal="add", seasonal_periods=7)
            fit = ExponentialSmoothing(ser, **kw).fit()
            fc = fit.forecast(14)
            sd = float(np.std(fit.resid))
            fig = go.Figure()
            fig.add_scatter(x=ser.index, y=ser.values, name="Observed",
                            line=dict(color=SOFT_GREEN, width=2))
            fig.add_scatter(x=fc.index, y=fc.values + 1.96 * sd, mode="lines",
                            line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=fc.index, y=fc.values - 1.96 * sd, mode="lines",
                            line=dict(width=0), fill="tonexty",
                            fillcolor="rgba(230,159,0,0.20)", name="95% range")
            fig.add_scatter(x=fc.index, y=fc.values, name="Forecast",
                            line=dict(color=AMBER, width=2.5, dash="dash"))
            fig.add_hline(y=hazard_thr, line_dash="dot", line_color=LINE_LIGHT,
                          annotation_text="Alert threshold")
            fig.update_layout(height=380, hovermode="x unified",
                              margin=dict(l=10, r=10, t=10, b=10),
                              yaxis_title="Mean hazard index",
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, width="stretch")
            st.caption("Method: damped Holt-Winters exponential smoothing; shaded band is "
                       "±1.96 × residual standard deviation. Indicative only, not a guarantee.")
        except Exception as e:
            st.warning(f"Forecast could not be fitted for this selection ({e}).")

    # ---- 3. Anomaly detection
    st.markdown("#### Sensor anomaly detection")
    metric = st.selectbox("Sensor", ["noise_db", "dust_pm25", "vibration_mm_s"])
    A = S[["timestamp", "zone", metric]].copy()
    A["z"] = A.groupby("zone")[metric].transform(lambda s: (s - s.mean()) / s.std())
    A["anomaly"] = A["z"].abs() > 3
    a1, a2 = st.columns(2)
    a1.metric("Anomalous readings", f"{int(A['anomaly'].sum()):,}")
    a2.metric("Share of all readings", f"{A['anomaly'].mean() * 100:.2f}%")
    normal = A[~A["anomaly"]]
    normal = normal.sample(min(len(normal), 4000), random_state=cfg.SEED)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=normal["timestamp"], y=normal[metric], mode="markers",
                               name="Normal",
                               marker=dict(size=3, color=SOFT_GREEN, opacity=0.35)))
    fig.add_trace(go.Scattergl(x=A[A["anomaly"]]["timestamp"], y=A[A["anomaly"]][metric],
                               mode="markers", name="Anomaly (|z| > 3)",
                               marker=dict(size=7, color=RED, symbol="x")))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=metric,
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
    st.caption("A reading is flagged when it is more than 3 standard deviations from its "
               "own zone's mean (z-score rule).")

# ======================= ABOUT & METHODOLOGY =======================
with tab_about:
    st.markdown("#### About this project")
    st.markdown(f"""
Safety and cost analytics for the **{cfg.SITE_NAME}**, built for the Data Visualization Lab
(ADS 0613-216), Green University of Bangladesh.

**Data.** The dataset is **synthetic**, generated with a fixed random seed (the roll number),
so every result is reproducible. It covers sensors, worker GPS, daily budget, equipment usage,
incidents and milestone tasks.

**Pipeline.** Stage 1 cleaning (missing values, GPS and sensor outliers, budget ratios; see
`cleaning_log.csv`) → Stage 2 static charts → Stage 3 spatial and time analysis →
Stage 4 this dashboard → Stage 5 statistics and ethics.

**How to read the alerts.**
- Zone status uses the 95th-percentile hazard index of the last 7 days in the selected range.
- ALERT when it is at or above the threshold, WATCH from 90% of the threshold, otherwise SAFE.
- Cost overrun = actual cost ÷ planned cost − 1. Status is always written as text, not colour alone.
- Sensor and equipment data are site-wide, so the contractor filter does not apply to them.

**Limitations.** Synthetic data may not match a real site. The forecast is a simple statistical
model and the anomaly rule assumes roughly normal readings.

**Ethics.** Worker GPS here is simulated. On a real site, tracking needs consent, anonymisation
or aggregation, and a clear purpose limited to safety.
""")
    st.markdown("#### Data dictionary (main columns)")
    st.dataframe(pd.DataFrame({
        "Column": ["hazard_index", "noise_db", "dust_pm25", "vibration_mm_s",
                   "planned_cost_bdt", "actual_cost_bdt", "cost_variance_pct", "delay_days"],
        "Meaning": ["Composite hazard score per zone-hour (0 to 1)", "Noise level (dB)",
                    "Fine dust PM2.5", "Vibration (mm/s)", "Planned daily cost (BDT)",
                    "Actual daily cost (BDT)", "Actual vs planned cost (%)",
                    "Days a milestone finished late"]}),
        width="stretch", hide_index=True)

# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------
st.markdown("""
<div style="text-align:center;opacity:.7;font-size:.85rem;margin-top:40px;padding:18px;
border-top:1px solid rgba(255,255,255,.1)">
Green University of Bangladesh · Department of AI and Data Science<br>
Built by Mehedi Hasan Ashik ·
<a href="https://github.com/Mehedi-Ashik/construction-data-visualization" target="_blank">GitHub</a>
</div>
""", unsafe_allow_html=True)