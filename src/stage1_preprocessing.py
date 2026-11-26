"""
stage1_preprocessing.py
Stage 1: Data Preparation and Exploratory Data Analysis
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14 - Construction Site Safety & Cost Visualizer

What this script does
  1. Loads the 7 raw CSV files from data/raw/
  2. IoT sensor logs : removes duplicates, spikes and outliers, fills missing readings
  3. Worker GPS      : removes GPS noise (spikes, dropouts) and smooths each worker path
  4. Daily budget    : fixes decimal-slip entries, fills missing actuals, normalizes spending
  5. Equipment/incidents/tasks : cleans and prepares derived columns
  6. Builds one daily master table (cleaned_data.csv)
  7. Saves cleaned files, a cleaning log, before/after figures and a quick EDA summary

Run:  python src/stage1_preprocessing.py
"""
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import seaborn as sns

import config as cfg

pd.options.display.width = 140
sns.set_theme(style="whitegrid")

SENSORS = ["noise_db", "dust_pm25", "vibration_mm_s", "temperature_c"]
SENSOR_COLS = SENSORS + ["hazard_index"]
LOG = []                                    # cleaning log (used in the report)


# ======================================================================
# Helpers
# ======================================================================
def log(dataset: str, issue: str, action: str, count) -> None:
    LOG.append({"dataset": dataset, "issue": issue, "action": action,
                "records_affected": int(count)})
    print(f"  [{dataset}] {issue}: {int(count):,} -> {action}")


def minmax(s: pd.Series) -> pd.Series:
    """Min-max scaling to the 0-1 range."""
    span = s.max() - s.min()
    return (s - s.min()) / span if span else s * 0.0


def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=200)
    fig.savefig(cfg.FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)


# ======================================================================
# 1. Load raw data
# ======================================================================
def load_raw() -> dict:
    r = cfg.RAW_DIR
    return {
        "sensors":   pd.read_csv(r / "sensor_logs.csv", parse_dates=["timestamp"]),
        "gps":       pd.read_csv(r / "worker_gps.csv", parse_dates=["timestamp"]),
        "budget":    pd.read_csv(r / "daily_budget.csv", parse_dates=["date"]),
        "equipment": pd.read_csv(r / "equipment_usage.csv", parse_dates=["date"]),
        "incidents": pd.read_csv(r / "incidents.csv", parse_dates=["timestamp"]),
        "tasks":     pd.read_csv(r / "milestone_tasks.csv",
                                 parse_dates=["planned_start", "planned_end",
                                              "actual_start", "actual_end"]),
        "weather":   pd.read_csv(r / "daily_weather.csv", parse_dates=["date"]),
    }


def missing_summary(raw: dict) -> pd.DataFrame:
    rows = []
    for name, df in raw.items():
        for col in df.columns:
            n = int(df[col].isna().sum())
            if n:
                rows.append({"dataset": name, "column": col, "missing": n,
                             "pct": 100 * n / len(df)})
    return pd.DataFrame(rows).sort_values("pct", ascending=False)


# ======================================================================
# 2. IoT safety sensor logs
# ======================================================================
def clean_sensors(df: pd.DataFrame) -> pd.DataFrame:
    print("\nSENSOR LOGS")
    n0 = len(df)
    df = df.drop_duplicates(subset=["timestamp", "zone"], keep="first")
    log("sensors", "duplicate packets", "dropped", n0 - len(df))
    df = df.sort_values(["zone", "timestamp"]).reset_index(drop=True)

    # --- outliers -> NaN (physical limits + rolling-median spike test) ---
    m = df["noise_db"] > 110
    log("sensors", "noise spikes (> 110 dB)", "set to NaN", m.sum())
    df.loc[m, "noise_db"] = np.nan

    m = df["vibration_mm_s"] > 12
    log("sensors", "vibration spikes (> 12 mm/s)", "set to NaN", m.sum())
    df.loc[m, "vibration_mm_s"] = np.nan

    roll = df.groupby("zone")["dust_pm25"].transform(
        lambda s: s.rolling(9, center=True, min_periods=3).median())
    m = df["dust_pm25"] > 3 * roll
    log("sensors", "dust spikes (> 3x rolling median)", "set to NaN", m.sum())
    df.loc[m, "dust_pm25"] = np.nan

    # --- missing values: short gaps interpolated, long outages -> zone-hour median ---
    df["hour"] = df["timestamp"].dt.hour
    total_missing = int(df[SENSOR_COLS].isna().sum().sum())
    df[SENSOR_COLS] = df.groupby("zone")[SENSOR_COLS].transform(
        lambda s: s.interpolate(limit=6, limit_direction="both"))
    remaining = int(df[SENSOR_COLS].isna().sum().sum())
    for c in SENSOR_COLS:
        med = df.groupby(["zone", "hour"])[c].transform("median")
        df[c] = df[c].fillna(med)
    log("sensors", "missing readings + removed spikes (short gaps <= 6 h)",
        "linear interpolation", total_missing - remaining)
    log("sensors", "sensor outage blocks (long gaps)",
        "filled with zone-hour median", remaining)

    # --- derived columns ---
    df["date"] = df["timestamp"].dt.normalize()
    df["day_of_week"] = df["timestamp"].dt.day_name()
    df["noise_alert"] = (df["noise_db"] > cfg.NOISE_DB_LIMIT).astype(int)
    df["dust_alert"] = (df["dust_pm25"] > cfg.DUST_PM25_LIMIT).astype(int)
    df["vibration_alert"] = (df["vibration_mm_s"] > cfg.VIBRATION_LIMIT).astype(int)
    df["hazard_alert"] = (df["hazard_index"] >= cfg.HAZARD_ALERT_THRESHOLD).astype(int)

    # --- normalization (min-max, 0-1) ---
    for c in SENSOR_COLS:
        df[f"{c}_norm"] = minmax(df[c]).round(4)

    return df.sort_values(["timestamp", "zone"]).reset_index(drop=True)


# ======================================================================
# 3. Worker GPS movement
# ======================================================================
def clean_gps(df: pd.DataFrame) -> pd.DataFrame:
    print("\nWORKER GPS")
    df = df.sort_values(["worker_id", "timestamp"]).reset_index(drop=True)
    df["date"] = df["timestamp"].dt.normalize()
    df["hour"] = df["timestamp"].dt.hour

    missing = df["x_m"].isna() | df["y_m"].isna()
    margin = 10                                           # metres outside the fence
    outside = ((df["x_m"] < -margin) | (df["x_m"] > cfg.SITE_WIDTH_M + margin) |
               (df["y_m"] < -margin) | (df["y_m"] > cfg.SITE_LENGTH_M + margin))
    poor_accuracy = df["gps_accuracy_m"] > 20
    spike = (outside | poor_accuracy) & ~missing

    log("gps", "dropped fixes (NaN coordinates)", "interpolated", missing.sum())
    log("gps", "GPS spikes (poor accuracy / outside site fence)",
        "replaced by interpolation", spike.sum())

    df["gps_corrected"] = (missing | spike).astype(int)
    df.loc[spike, ["x_m", "y_m"]] = np.nan

    # interpolate inside each worker-day, then smooth with a rolling median(3)
    for c in ["x_m", "y_m"]:
        df[c] = df.groupby(["worker_id", "date"], sort=False)[c].transform(
            lambda s: s.interpolate(limit_direction="both"))
    for c in ["x_m", "y_m"]:
        df[c] = df.groupby(["worker_id", "date"], sort=False)[c].transform(
            lambda s: s.rolling(3, center=True, min_periods=1).median())

    # keep every worker inside the bounding box of the assigned zone
    for axis, lo, hi in (("x_m", "x0", "x1"), ("y_m", "y0", "y1")):
        lower = df["assigned_zone"].map({z: v[lo] for z, v in cfg.ZONES.items()})
        upper = df["assigned_zone"].map({z: v[hi] for z, v in cfg.ZONES.items()})
        df[axis] = df[axis].clip(lower=lower, upper=upper).round(2)

    log("gps", "positions clipped to assigned zone + smoothed", "rolling median(3)", len(df))
    return df


# ======================================================================
# 4. Daily budget
# ======================================================================
def clean_budget(df: pd.DataFrame) -> pd.DataFrame:
    print("\nDAILY BUDGET")
    df = df.copy()
    ratio_raw = df["actual_cost_bdt"] / df["planned_cost_bdt"]

    too_high = ratio_raw > 3                    # decimal slip: value entered x10
    too_low = ratio_raw < 0.3                   # decimal slip: value entered /10
    df.loc[too_high, "actual_cost_bdt"] = df.loc[too_high, "actual_cost_bdt"] / 10
    df.loc[too_low, "actual_cost_bdt"] = df.loc[too_low, "actual_cost_bdt"] * 10
    df["slip_corrected"] = (too_high | too_low).astype(int)
    log("budget", "decimal-slip entries (x10 or /10)", "corrected by factor 10",
        (too_high | too_low).sum())

    miss = df["actual_cost_bdt"].isna()
    ratio = df["actual_cost_bdt"] / df["planned_cost_bdt"]
    med = ratio.groupby([df["contractor"], df["category"]]).transform("median")
    df.loc[miss, "actual_cost_bdt"] = (df.loc[miss, "planned_cost_bdt"] * med[miss]).round(0)
    df["actual_imputed"] = miss.astype(int)
    log("budget", "missing actual cost", "planned x median ratio (contractor, category)",
        miss.sum())

    # variance metrics
    df["cost_variance_bdt"] = df["actual_cost_bdt"] - df["planned_cost_bdt"]
    df["cost_variance_pct"] = (df["cost_variance_bdt"] / df["planned_cost_bdt"] * 100).round(2)

    # normalization of daily spending (within each cost category)
    g = df.groupby("category")["actual_cost_bdt"]
    df["actual_cost_norm"] = g.transform(lambda s: (s - s.min()) / (s.max() - s.min())).round(4)
    df["actual_cost_z"] = g.transform(lambda s: (s - s.mean()) / s.std()).round(4)
    return df


def daily_cost_summary(budget: pd.DataFrame) -> pd.DataFrame:
    d = budget.groupby("date").agg(
        planned_cost_bdt=("planned_cost_bdt", "sum"),
        actual_cost_bdt=("actual_cost_bdt", "sum")).reset_index()
    d["variance_bdt"] = d["actual_cost_bdt"] - d["planned_cost_bdt"]
    d["variance_pct"] = (d["variance_bdt"] / d["planned_cost_bdt"] * 100).round(2)
    d["cum_planned_bdt"] = d["planned_cost_bdt"].cumsum()
    d["cum_actual_bdt"] = d["actual_cost_bdt"].cumsum()
    d["actual_cost_norm"] = minmax(d["actual_cost_bdt"]).round(4)
    return d


# ======================================================================
# 5. Equipment, incidents, tasks
# ======================================================================
def clean_equipment(df: pd.DataFrame) -> pd.DataFrame:
    print("\nEQUIPMENT USAGE")
    df = df.copy()
    used = df["hours_used"] >= 2
    rate = (df["fuel_liters"] / df["hours_used"]).where(used)
    rate_med = rate.groupby(df["equipment"]).transform("median")
    expected = df["hours_used"] * rate_med

    spike = df["fuel_liters"] > 3 * expected + 5
    miss = df["fuel_liters"].isna()
    log("equipment", "fuel meter errors (> 3x expected)", "replaced by expected fuel", spike.sum())
    log("equipment", "missing fuel logs", "replaced by expected fuel", miss.sum())
    df.loc[spike | miss, "fuel_liters"] = expected[spike | miss]
    df["fuel_liters"] = df["fuel_liters"].round(1)

    for c in ["hours_used", "idle_hours", "breakdown_hours", "utilization_pct",
              "fuel_liters", "load_factor_pct", "operating_cost_bdt"]:
        df[f"{c}_norm"] = minmax(df[c]).round(4)
    return df


def clean_incidents(df: pd.DataFrame) -> pd.DataFrame:
    print("\nINCIDENTS")
    df = df.copy()
    miss = df["estimated_cost_bdt"].isna()
    med = df.groupby("severity")["estimated_cost_bdt"].transform("median")
    df["cost_imputed"] = miss.astype(int)
    df["estimated_cost_bdt"] = (df["estimated_cost_bdt"].fillna(med)
                                .fillna(df["estimated_cost_bdt"].median()).round(0))
    log("incidents", "missing estimated cost", "median cost of same severity", miss.sum())
    log("incidents", "reporting delay blank (incident not reported)",
        "kept as NaN (needed for Stage 5 bias audit)", df["reporting_delay_hours"].isna().sum())

    df["date"] = df["timestamp"].dt.normalize()
    df["hour"] = df["timestamp"].dt.hour
    df["severity_rank"] = df["severity"].map(
        {"Near-miss": 0, "Minor": 1, "Major": 2, "Critical": 3})
    return df


def clean_tasks(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["planned_duration_days"] = (df["planned_end"] - df["planned_start"]).dt.days
    df["actual_duration_days"] = (df["actual_end"] - df["actual_start"]).dt.days
    df["is_delayed"] = (df["delay_days"] > 0).astype(int)
    return df


# ======================================================================
# 6. Daily master table  ->  data/processed/cleaned_data.csv
# ======================================================================
def build_master(sensors, budget_daily, equipment, incidents, weather) -> pd.DataFrame:
    s = sensors.groupby("date").agg(
        avg_noise_db=("noise_db", "mean"), max_noise_db=("noise_db", "max"),
        avg_dust_pm25=("dust_pm25", "mean"), max_vibration_mm_s=("vibration_mm_s", "max"),
        avg_temperature_c=("temperature_c", "mean"),
        avg_hazard_index=("hazard_index", "mean"), max_hazard_index=("hazard_index", "max"),
        worker_hours=("active_workers", "sum"),
        hazard_alert_hours=("hazard_alert", "sum")).reset_index()
    inc = incidents.groupby("date").agg(
        incidents=("incident_id", "count"), injured_workers=("injured_workers", "sum")).reset_index()
    eq = equipment.groupby("date").agg(
        equip_hours_used=("hours_used", "sum"),
        equip_breakdown_hours=("breakdown_hours", "sum"),
        avg_equip_utilization_pct=("utilization_pct", "mean"),
        fuel_liters=("fuel_liters", "sum")).reset_index()

    m = (weather.merge(s, on="date", how="left")
                .merge(inc, on="date", how="left")
                .merge(budget_daily, on="date", how="left")
                .merge(eq, on="date", how="left"))
    m[["incidents", "injured_workers"]] = m[["incidents", "injured_workers"]].fillna(0).astype(int)
    m["day_of_week"] = m["date"].dt.day_name()
    m["month"] = m["date"].dt.strftime("%Y-%m")
    m["is_friday"] = (m["date"].dt.dayofweek == 4).astype(int)
    return m.round(3)


# ======================================================================
# 7. Validation
# ======================================================================
def validate(sensors, gps, budget, equipment, incidents, master) -> None:
    print("\nVALIDATION")
    checks = {
        "sensors: no missing values": sensors[SENSOR_COLS].isna().sum().sum() == 0,
        "sensors: no duplicate (timestamp, zone)": not sensors.duplicated(["timestamp", "zone"]).any(),
        "gps: no missing coordinates": gps[["x_m", "y_m"]].isna().sum().sum() == 0,
        "gps: all points inside site fence": bool(gps["x_m"].between(0, cfg.SITE_WIDTH_M).all()
                                                  and gps["y_m"].between(0, cfg.SITE_LENGTH_M).all()),
        "budget: no missing actual cost": budget["actual_cost_bdt"].isna().sum() == 0,
        "budget: variance within -60%..+120%": bool(budget["cost_variance_pct"].between(-60, 120).all()),
        "equipment: no missing fuel": equipment["fuel_liters"].isna().sum() == 0,
        "incidents: no missing cost": incidents["estimated_cost_bdt"].isna().sum() == 0,
        "master: 180 daily rows": len(master) == cfg.PROJECT_DAYS,
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


# ======================================================================
# 8. Figures (before / after cleaning)
# ======================================================================
def make_figures(raw, sensors, gps, budget, missing_df) -> None:
    # --- Fig 1: missing values per column (raw data) ---
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = missing_df["dataset"] + "." + missing_df["column"]
    ax.barh(labels, missing_df["pct"], color="#c0392b")
    ax.invert_yaxis()
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Missing Values per Column (raw data)")
    save_fig(fig, "stage1_missing_values")

    # --- Fig 2: GPS noise before vs after ---
    raw_s = raw["gps"].dropna(subset=["x_m", "y_m"]).sample(15000, random_state=cfg.SEED)
    clean_s = gps.sample(15000, random_state=cfg.SEED)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, data, title in ((axes[0], raw_s, "Raw GPS (with noise spikes)"),
                            (axes[1], clean_s, "Cleaned GPS")):
        ax.scatter(data["x_m"], data["y_m"], s=2, alpha=0.3, color="#2c3e50")
        ax.add_patch(Rectangle((0, 0), cfg.SITE_WIDTH_M, cfg.SITE_LENGTH_M,
                               fill=False, edgecolor="red", linewidth=1.5))
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
    axes[1].set_xlim(-10, cfg.SITE_WIDTH_M + 10)
    axes[1].set_ylim(-10, cfg.SITE_LENGTH_M + 10)
    save_fig(fig, "stage1_gps_before_after")

    # --- Fig 3: sensor distributions before vs after ---
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))
    for ax, col in zip(axes, SENSORS):
        ax.boxplot([raw["sensors"][col].dropna(), sensors[col]], showfliers=True,
                   flierprops={"markersize": 2, "alpha": 0.4})
        ax.set_xticklabels(["raw", "clean"])
        ax.set_title(col)
    fig.suptitle("Sensor Readings Before vs After Cleaning")
    save_fig(fig, "stage1_sensor_before_after")

    # --- Fig 4: budget actual/planned ratio before vs after ---
    before = (raw["budget"]["actual_cost_bdt"] / raw["budget"]["planned_cost_bdt"]).dropna()
    after = budget["actual_cost_bdt"] / budget["planned_cost_bdt"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(np.log10(before), bins=60, color="#c0392b")
    axes[0].set_xlabel("log10(actual / planned)")
    axes[0].set_title("Before: decimal slips visible as side peaks")
    axes[1].hist(after, bins=60, color="#27ae60")
    axes[1].set_xlabel("actual / planned")
    axes[1].set_title("After correction")
    save_fig(fig, "stage1_budget_ratio_before_after")


# ======================================================================
# 9. Quick EDA
# ======================================================================
def quick_eda(sensors, budget, incidents, tasks, master) -> None:
    print("\n" + "=" * 60)
    print("QUICK EDA")
    print("=" * 60)
    print("\nDaily master table (numeric summary):")
    print(master.select_dtypes("number").describe().T[["mean", "std", "min", "max"]].round(2))
    print("\nAverage hazard index by zone:")
    print(sensors.groupby("zone")["hazard_index"].mean().sort_values(ascending=False).round(3))
    print("\nIncidents by severity:")
    print(incidents["severity"].value_counts())
    print("\nAverage cost variance % by contractor:")
    print(budget.groupby("contractor")["cost_variance_pct"].mean().round(2))
    print("\nAverage task delay (days) by contractor:")
    print(tasks.groupby("contractor")["delay_days"].mean().round(2))


# ======================================================================
# Main
# ======================================================================
def main() -> None:
    cfg.ensure_dirs()
    print("=" * 60)
    print("STAGE 1: DATA PREPARATION & EDA  (seed", cfg.SEED, ")")
    print("=" * 60)

    raw = load_raw()
    missing_df = missing_summary(raw)

    sensors = clean_sensors(raw["sensors"])
    gps = clean_gps(raw["gps"])
    budget = clean_budget(raw["budget"])
    budget_daily = daily_cost_summary(budget)
    equipment = clean_equipment(raw["equipment"])
    incidents = clean_incidents(raw["incidents"])
    tasks = clean_tasks(raw["tasks"])
    weather = raw["weather"].copy()
    master = build_master(sensors, budget_daily, equipment, incidents, weather)

    validate(sensors, gps, budget, equipment, incidents, master)

    outputs = {
        "cleaned_data.csv": master,                 # main cleaned dataset (daily)
        "sensor_logs_clean.csv": sensors,
        "worker_gps_clean.csv": gps,
        "daily_budget_clean.csv": budget,
        "daily_cost_summary.csv": budget_daily,
        "equipment_usage_clean.csv": equipment,
        "incidents_clean.csv": incidents,
        "milestone_tasks_clean.csv": tasks,
        "daily_weather_clean.csv": weather,
        "cleaning_log.csv": pd.DataFrame(LOG),
    }
    print("\nSAVED FILES (data/processed/)")
    for name, df in outputs.items():
        df.to_csv(cfg.PROCESSED_DIR / name, index=False)
        print(f"  {name:<28}{len(df):>9,} rows  {df.shape[1]:>3} cols")

    make_figures(raw, sensors, gps, budget, missing_df)
    print("\nFigures saved to figures/ (stage1_*.png and .pdf)")

    quick_eda(sensors, budget, incidents, tasks, master)
    print("\nStage 1 complete.")


if __name__ == "__main__":
    main()