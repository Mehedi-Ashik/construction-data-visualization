"""
stage4_dashboard.py
Stage 4: Interactive Dashboard and Storytelling (Streamlit + Plotly)
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14 - Construction Site Safety & Cost Visualizer

Features
  - Sidebar filters : date range, contractor selector, zone selector,
                      hazard alert threshold slider, budget overrun threshold slider
  - Auto-generated data story + KPI cards
  - Safety alert cards per zone and budget alert cards per contractor
  - Tabs : Safety | Cost | Equipment & Schedule | Data
  - Synchronized hover tooltips (unified x-axis hover on all time series)

Run:  python -m streamlit run src/stage4_dashboard.py      (run stage1 first)
"""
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
st.set_page_config(page_title="Construction Safety & Cost Dashboard", layout="wide")

ZONE_ORDER = list(cfg.ZONES.keys())
CONTRACTOR_ORDER = list(cfg.CONTRACTORS.keys())
SEV_ORDER = ["Near-miss", "Minor", "Major", "Critical"]
RED, AMBER, GREEN, GREY = "#D55E00", "#E69F00", "#009E73", "#888888"
SEV_COLORS = {"Near-miss": "#56B4E9", "Minor": "#E69F00", "Major": "#D55E00", "Critical": "#CC79A7"}
CONTRACTOR_COLORS = dict(zip(CONTRACTOR_ORDER, ["#0072B2", "#D55E00", "#009E73", "#E69F00"]))

# Sequential colour scale for hazard: light yellow (low) -> dark red (high)
HAZARD_SCALE = "YlOrRd"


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
    return (f'<div style="border-left:8px solid {color};background:rgba(128,128,128,0.10);'
            f'padding:10px 14px;border-radius:6px;margin-bottom:10px">'
            f'<div style="font-weight:700">{title}</div>'
            f'<div style="color:{color};font-weight:800;letter-spacing:0.5px">{status}</div>'
            f'<div style="font-size:0.85rem;opacity:0.9">{body}</div></div>')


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
# Header, data story, KPIs
# ----------------------------------------------------------------------
st.title(f"{cfg.SITE_NAME}: Safety & Cost Dashboard")
st.caption(f"Data Visualization Lab (ADS 0613-216) | Project 14 | Roll {cfg.ROLL_NUMBER} | "
           f"{d0:%d %b %Y} to {d1:%d %b %Y}")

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
st.info("**Data story**\n\n" + "\n".join(f"- {s}" for s in story))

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
tab_safety, tab_cost, tab_equip, tab_data = st.tabs(
    ["Safety", "Cost", "Equipment & Schedule", "Data"])

# ======================= SAFETY =======================
with tab_safety:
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
                    line=dict(color="#555555", width=1, dash="dot"), secondary_y=False)
    fig.add_scatter(x=daily["date"], y=[hazard_thr] * len(daily), name="Alert threshold",
                    line=dict(color="black", width=1.5, dash="dash"), secondary_y=False)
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
        fig.add_hline(y=budget_thr, line_dash="dash", line_color="black",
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
        fig.add_hline(y=0, line_color="black", line_width=1)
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
                          color_discrete_map={"Planned": "#56B4E9", "Actual": RED},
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

st.caption("Course project | Green University of Bangladesh | Department of AI and Data Science")