"""
stage3_spatial_time.py
Stage 3: Geospatial and Time-Series Visualization
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14 - Construction Site Safety & Cost Visualizer

Outputs (figures/):
  stage3_site_hazard_map.png/.pdf : 2D site hazard zone map + worker GPS density map
  stage3_site_hazard_map.html     : interactive Folium map of the site (zones + GPS heat layer)
  stage3_time_series.png/.pdf     : daily hazard vs rainfall, cumulative cost, daily incidents
  stage3_calendar_heatmap.png/.pdf: weekday x week calendar of hazard and incidents
  stage3_decomposition.png/.pdf   : seasonal decomposition (weekly) of the daily hazard index
  stage3_gantt_progress.png/.pdf  : milestone Gantt (planned vs actual) + completion S-curve

Run:  python src/stage3_spatial_time.py      (run stage1 first)
"""
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_hex
from matplotlib.patches import Patch, Rectangle
import folium
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

import config as cfg

sns.set_theme(style="whitegrid", context="notebook")
ZONE_ORDER = list(cfg.ZONES.keys())
CMAP = plt.get_cmap("magma_r")
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Approximate real-world anchor (Dhaka) for the interactive map.
# The south-west corner of the site (x=0 m, y=0 m) is placed here.
SITE_LAT, SITE_LON = 23.8103, 90.4125


# ======================================================================
# Helpers
# ======================================================================
def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=200)
    fig.savefig(cfg.FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"  saved: {name}.png / .pdf")


def load_data():
    p = cfg.PROCESSED_DIR
    sensors = pd.read_csv(p / "sensor_logs_clean.csv", parse_dates=["timestamp", "date"])
    gps = pd.read_csv(p / "worker_gps_clean.csv", parse_dates=["timestamp", "date"])
    incidents = pd.read_csv(p / "incidents_clean.csv", parse_dates=["timestamp", "date"])
    tasks = pd.read_csv(p / "milestone_tasks_clean.csv",
                        parse_dates=["planned_start", "planned_end", "actual_start", "actual_end"])
    master = pd.read_csv(p / "cleaned_data.csv", parse_dates=["date"])
    return sensors, gps, incidents, tasks, master


def zone_label(zone: str):
    code, rest = zone.split("-", 1)
    return code, rest.replace("-", " ")


# ======================================================================
# 1. 2D site hazard map (static)
# ======================================================================
def zone_statistics(sensors, incidents) -> pd.DataFrame:
    stats = sensors.groupby("zone").agg(hazard=("hazard_index", "mean"),
                                        alert_pct=("hazard_alert", "mean")).reindex(ZONE_ORDER)
    stats["alert_pct"] *= 100
    stats["incidents"] = incidents.groupby("zone").size().reindex(ZONE_ORDER).fillna(0).astype(int)
    return stats


def fig_site_map(stats: pd.DataFrame, gps: pd.DataFrame) -> None:
    norm = Normalize(vmin=stats["hazard"].min() * 0.8, vmax=stats["hazard"].max() * 1.05)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # --- panel 1: hazard zones ---
    ax = axes[0]
    for zone, z in cfg.ZONES.items():
        row = stats.loc[zone]
        color = CMAP(norm(row["hazard"]))
        ax.add_patch(Rectangle((z["x0"], z["y0"]), z["x1"] - z["x0"], z["y1"] - z["y0"],
                               facecolor=color, edgecolor="white", linewidth=3))
        code, name = zone_label(zone)
        txt = "white" if norm(row["hazard"]) > 0.55 else "black"
        ax.text((z["x0"] + z["x1"]) / 2, (z["y0"] + z["y1"]) / 2,
                f"{code}\n{name}\nHazard {row['hazard']:.2f}\n"
                f"Alert hours {row['alert_pct']:.1f}%\nIncidents {row['incidents']}",
                ha="center", va="center", fontsize=9, color=txt, fontweight="bold")
    ax.set_xlim(0, cfg.SITE_WIDTH_M)
    ax.set_ylim(0, cfg.SITE_LENGTH_M)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Site Hazard Zones (mean hazard index)")
    ax.grid(False)
    fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=ax, fraction=0.046, pad=0.03,
                 label="Mean hazard index (0-1)")

    # --- panel 2: worker density ---
    ax = axes[1]
    hb = ax.hexbin(gps["x_m"], gps["y_m"], gridsize=35, cmap="viridis", mincnt=1,
                   extent=(0, cfg.SITE_WIDTH_M, 0, cfg.SITE_LENGTH_M))
    for zone, z in cfg.ZONES.items():
        ax.add_patch(Rectangle((z["x0"], z["y0"]), z["x1"] - z["x0"], z["y1"] - z["y0"],
                               fill=False, edgecolor="white", linewidth=2))
        ax.text(z["x0"] + 1.5, z["y1"] - 2.5, zone_label(zone)[0],
                color="white", fontsize=10, fontweight="bold")
    ax.set_xlim(0, cfg.SITE_WIDTH_M)
    ax.set_ylim(0, cfg.SITE_LENGTH_M)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Worker Presence Density (cleaned GPS fixes)")
    ax.grid(False)
    fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03, label="GPS fixes per cell")

    fig.suptitle(f"{cfg.SITE_NAME}: 2D Hazard and Movement Map",
                 fontsize=14, fontweight="bold")
    save_fig(fig, "stage3_site_hazard_map")


# ======================================================================
# 2. Interactive Folium map
# ======================================================================
def folium_site_map(stats: pd.DataFrame, gps: pd.DataFrame) -> None:
    dlat = 1 / 111_320
    dlon = 1 / (111_320 * np.cos(np.radians(SITE_LAT)))

    def to_latlon(x, y):
        return SITE_LAT + y * dlat, SITE_LON + x * dlon

    centre = to_latlon(cfg.SITE_WIDTH_M / 2, cfg.SITE_LENGTH_M / 2)
    m = folium.Map(location=centre, zoom_start=19, max_zoom=21, tiles="OpenStreetMap")
    norm = Normalize(vmin=stats["hazard"].min() * 0.8, vmax=stats["hazard"].max() * 1.05)

    zones_layer = folium.FeatureGroup(name="Hazard zones")
    for zone, z in cfg.ZONES.items():
        row = stats.loc[zone]
        sw = to_latlon(z["x0"], z["y0"])
        ne = to_latlon(z["x1"], z["y1"])
        tip = (f"<b>{zone}</b><br>Mean hazard: {row['hazard']:.3f}<br>"
               f"Alert hours: {row['alert_pct']:.1f}%<br>Incidents: {row['incidents']}")
        folium.Rectangle(bounds=[sw, ne], color="#222222", weight=2, fill=True,
                         fill_color=to_hex(CMAP(norm(row["hazard"]))), fill_opacity=0.6,
                         tooltip=tip).add_to(zones_layer)
    zones_layer.add_to(m)

    sample = gps.sample(6000, random_state=cfg.SEED)
    pts = [list(to_latlon(x, y)) for x, y in zip(sample["x_m"], sample["y_m"])]
    HeatMap(pts, radius=9, blur=12, name="Worker density").add_to(m)

    folium.Marker(centre, tooltip=cfg.SITE_NAME).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(str(cfg.FIGURES_DIR / "stage3_site_hazard_map.html"))
    print("  saved: stage3_site_hazard_map.html (open in a browser)")


# ======================================================================
# 3. Time series: hazard vs rain, cumulative cost, incidents
# ======================================================================
def fig_time_series(master: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

    ax = axes[0]
    ax.plot(master["date"], master["avg_hazard_index"], color="#999999", linewidth=1,
            label="Daily mean")
    ax.plot(master["date"], master["avg_hazard_index"].rolling(7, center=True).mean(),
            color="#d55e00", linewidth=2.5, label="7-day rolling mean")
    ax.set_ylabel("Mean hazard index")
    ax.set_title("Daily Hazard Index and Rainfall")
    ax.legend(loc="upper left")
    ax_r = ax.twinx()
    ax_r.bar(master["date"], master["rain_mm"], width=1, color="#0072b2", alpha=0.35)
    ax_r.set_ylim(master["rain_mm"].max() * 3, 0)           # rain bars hang from the top
    ax_r.set_ylabel("Rainfall (mm)", color="#0072b2")
    ax_r.grid(False)

    ax = axes[1]
    ax.plot(master["date"], master["cum_planned_bdt"] / 1e6, color="#0072b2",
            linewidth=2.5, label="Cumulative planned")
    ax.plot(master["date"], master["cum_actual_bdt"] / 1e6, color="#d55e00",
            linewidth=2.5, label="Cumulative actual")
    ax.fill_between(master["date"], master["cum_planned_bdt"] / 1e6,
                    master["cum_actual_bdt"] / 1e6, color="#d55e00", alpha=0.15,
                    label="Cost overrun")
    ax.set_ylabel("Cost (million BDT)")
    ax.set_title("Cumulative Planned vs Actual Cost")
    ax.legend(loc="upper left")

    ax = axes[2]
    ax.bar(master["date"], master["incidents"], width=0.9, color="#bbbbbb", label="Daily incidents")
    ax.plot(master["date"], master["incidents"].rolling(7, center=True).mean(),
            color="#cc79a7", linewidth=2.5, label="7-day rolling mean")
    ax.set_ylabel("Incidents per day")
    ax.set_title("Safety Incidents")
    ax.legend(loc="upper left")

    axes[2].xaxis.set_major_locator(mdates.MonthLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Project Time-Series Overview", fontsize=14, fontweight="bold")
    save_fig(fig, "stage3_time_series")


# ======================================================================
# 4. Calendar heatmap
# ======================================================================
def fig_calendar(master: pd.DataFrame) -> None:
    df = master.copy()
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["weekday"] = df["date"].dt.dayofweek
    haz = df.pivot_table(index="weekday", columns="week", values="avg_hazard_index")
    inc = df.pivot_table(index="weekday", columns="week", values="incidents", aggfunc="sum")

    fig, axes = plt.subplots(2, 1, figsize=(15, 7.5))
    sns.heatmap(haz, ax=axes[0], cmap="magma_r", linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Mean hazard index"})
    axes[0].set_title("Calendar View: Mean Hazard Index")
    sns.heatmap(inc, ax=axes[1], cmap="viridis_r", linewidths=0.5, linecolor="white",
                annot=True, fmt=".0f", annot_kws={"size": 8},
                cbar_kws={"label": "Incidents"})
    axes[1].set_title("Calendar View: Incidents per Day")
    for ax in axes:
        ax.set_yticklabels(WEEKDAYS, rotation=0)
        ax.set_xlabel("ISO week of 2026")
        ax.set_ylabel("")
    fig.suptitle("Calendar Heatmaps (Fridays are the weekly holiday)",
                 fontsize=14, fontweight="bold")
    save_fig(fig, "stage3_calendar_heatmap")


# ======================================================================
# 5. Seasonal decomposition
# ======================================================================
def fig_decomposition(master: pd.DataFrame):
    s = master.set_index("date")["avg_hazard_index"].asfreq("D")
    res = seasonal_decompose(s, model="additive", period=7, extrapolate_trend="freq")

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    parts = [("Observed", res.observed, "#333333"), ("Trend", res.trend, "#0072b2"),
             ("Weekly seasonal", res.seasonal, "#009e73"), ("Residual", res.resid, "#d55e00")]
    for ax, (title, series, color) in zip(axes, parts):
        ax.plot(series.index, series.values, color=color, linewidth=1.6)
        ax.set_ylabel(title)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[3].axhline(0, color="black", linewidth=0.8)
    axes[3].xaxis.set_major_locator(mdates.MonthLocator())
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Seasonal Decomposition of Daily Hazard Index (additive, period = 7 days)",
                 fontsize=13, fontweight="bold")
    save_fig(fig, "stage3_decomposition")
    return res


# ======================================================================
# 6. Milestone Gantt + completion S-curve
# ======================================================================
def progress_curve(starts, ends, dates) -> np.ndarray:
    d = dates.values.astype("datetime64[D]")[:, None]
    s = starts.to_numpy().astype("datetime64[D]")[None, :]
    e = ends.to_numpy().astype("datetime64[D]")[None, :]
    frac = np.clip((d - s) / (e - s), 0, 1)
    return frac.mean(axis=1) * 100


def fig_gantt(tasks: pd.DataFrame):
    order = [m[0] for m in cfg.MILESTONES]
    ms = tasks.groupby("milestone").agg(
        p_start=("planned_start", "min"), p_end=("planned_end", "max"),
        a_start=("actual_start", "min"), a_end=("actual_end", "max"),
        avg_delay=("delay_days", "mean")).reindex(order)
    monitor_end = pd.Timestamp(cfg.PROJECT_START) + pd.Timedelta(days=cfg.PROJECT_DAYS - 1)

    dates = pd.date_range(tasks[["planned_start", "actual_start"]].min().min(),
                          tasks[["planned_end", "actual_end"]].max().max())
    planned_pct = progress_curve(tasks["planned_start"], tasks["planned_end"], dates)
    actual_pct = progress_curve(tasks["actual_start"], tasks["actual_end"], dates)

    fig, axes = plt.subplots(2, 1, figsize=(14, 11), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1]})
    # --- Gantt ---
    ax = axes[0]
    y = np.arange(len(ms))
    for i, (name, r) in enumerate(ms.iterrows()):
        ax.barh(i - 0.19, (r["p_end"] - r["p_start"]).days, left=mdates.date2num(r["p_start"]),
                height=0.34, color="#9ecae1", edgecolor="white")
        color = "#d55e00" if r["avg_delay"] > 0 else "#009e73"
        ax.barh(i + 0.19, (r["a_end"] - r["a_start"]).days, left=mdates.date2num(r["a_start"]),
                height=0.34, color=color, edgecolor="white")
        ax.text(mdates.date2num(r["a_end"]) + 1.5, i + 0.19, f"avg delay {r['avg_delay']:.1f} d",
                va="center", fontsize=8)
    ax.axvline(mdates.date2num(monitor_end), color="black", linestyle="--", linewidth=1)
    ax.text(mdates.date2num(monitor_end), -0.75, " end of monitored period", fontsize=8, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(ms.index)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.set_title("Milestone Gantt Chart: Planned vs Actual")
    ax.legend(handles=[Patch(color="#9ecae1", label="Planned"),
                       Patch(color="#d55e00", label="Actual (delayed)"),
                       Patch(color="#009e73", label="Actual (on time)")], loc="lower right")

    # --- S-curve ---
    ax = axes[1]
    ax.plot(dates, planned_pct, color="#0072b2", linewidth=2.5, label="Planned completion")
    ax.plot(dates, actual_pct, color="#d55e00", linewidth=2.5, label="Actual completion")
    ax.fill_between(dates, planned_pct, actual_pct, color="#d55e00", alpha=0.15)
    ax.axvline(monitor_end, color="black", linestyle="--", linewidth=1)
    ax.set_ylabel("Average task completion (%)")
    ax.set_title("Project Completion S-Curve (average over 80 tasks)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Project Milestones: Schedule Performance", fontsize=14, fontweight="bold")
    save_fig(fig, "stage3_gantt_progress")

    idx = int(np.searchsorted(dates.values, np.datetime64(monitor_end)))
    return ms, planned_pct[idx], actual_pct[idx]


# ======================================================================
# Key findings (useful for the report and the viva)
# ======================================================================
def print_findings(stats, res, ms, planned_end, actual_end) -> None:
    print("\nKEY FINDINGS")
    top = stats["hazard"].idxmax()
    print(f"  Highest-hazard zone       : {top} (hazard {stats.loc[top, 'hazard']:.3f}, "
          f"{stats.loc[top, 'incidents']} incidents)")
    print(f"  Most incidents            : {stats['incidents'].idxmax()} ({stats['incidents'].max()})")
    dow = res.seasonal.groupby(res.seasonal.index.dayofweek).mean()
    print(f"  Lowest weekly seasonal day: {WEEKDAYS[int(dow.idxmin())]} ({dow.min():+.3f})")
    print(f"  Highest weekly seasonal   : {WEEKDAYS[int(dow.idxmax())]} ({dow.max():+.3f})")
    worst = ms["avg_delay"].idxmax()
    print(f"  Most delayed milestone    : {worst} (avg {ms.loc[worst, 'avg_delay']:.1f} days)")
    print(f"  Completion at period end  : planned {planned_end:.1f}% vs actual {actual_end:.1f}%")


# ======================================================================
# Main
# ======================================================================
def main() -> None:
    cfg.ensure_dirs()
    print("=" * 60)
    print("STAGE 3: SPATIAL & TIME-SERIES VISUALIZATION")
    print("=" * 60)
    sensors, gps, incidents, tasks, master = load_data()
    stats = zone_statistics(sensors, incidents)

    fig_site_map(stats, gps)
    folium_site_map(stats, gps)
    fig_time_series(master)
    fig_calendar(master)
    res = fig_decomposition(master)
    ms, planned_end, actual_end = fig_gantt(tasks)

    print_findings(stats, res, ms, planned_end, actual_end)
    print("\nStage 3 complete. Figures saved to figures/")


if __name__ == "__main__":
    main()