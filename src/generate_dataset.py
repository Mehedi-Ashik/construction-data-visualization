"""
generate_dataset.py
Synthetic raw-data generator for the Construction Site Safety & Cost Visualizer.
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14

Creates 7 raw CSV files in data/raw/ (seeded with the roll number, so the
dataset is unique and fully reproducible). The files contain realistic data
problems on purpose (missing values, sensor spikes, GPS noise, duplicates,
unit-slip outliers) so that Stage 1 has real cleaning work to do.

Run:  python src/generate_dataset.py
"""
import numpy as np
import pandas as pd

import config as cfg

rng = np.random.default_rng(cfg.SEED)

# ----------------------------------------------------------------------
# Shared lookups derived from config.py
# ----------------------------------------------------------------------
ZONE_NAMES = list(cfg.ZONES.keys())
N_ZONES = len(ZONE_NAMES)
ZONE_RISK = np.array([cfg.ZONES[z]["base_risk"] for z in ZONE_NAMES])
CODE_IDX = {z.split("-")[0]: i for i, z in enumerate(ZONE_NAMES)}   # "Z1" -> 0

CONTRACTOR_NAMES = list(cfg.CONTRACTORS.keys())
EFFICIENCY = np.array([cfg.CONTRACTORS[c]["efficiency"] for c in CONTRACTOR_NAMES])
SAFETY = np.array([cfg.CONTRACTORS[c]["safety_culture"] for c in CONTRACTOR_NAMES])

N_DAYS = cfg.PROJECT_DAYS
START = pd.Timestamp(cfg.PROJECT_START)
DAY_INDEX = np.arange(N_DAYS)
DATES = START + pd.to_timedelta(DAY_INDEX, unit="D")
IS_FRIDAY = np.asarray(DATES.dayofweek == 4)        # weekly holiday in Bangladesh

# Which zones are busy during which milestone
MILESTONE_ZONES = {
    "Site Clearing":         ["Z1", "Z5"],
    "Excavation":            ["Z1"],
    "Foundation Work":       ["Z2"],
    "Column & Beam Casting": ["Z2", "Z3"],
    "Scaffolding Setup":     ["Z4"],
    "Slab Casting":          ["Z3", "Z4"],
    "Electrical Conduit":    ["Z6"],
    "Brickwork & Finishing": ["Z4", "Z5", "Z6"],
}

# Incident types per zone
INCIDENT_TYPES = {
    "Z1": ["Trench collapse", "Equipment collision", "Slip/Fall"],
    "Z2": ["Concrete burn", "Slip/Fall", "Equipment collision"],
    "Z3": ["Dropped load", "Crane overload", "Struck-by object"],
    "Z4": ["Fall from height", "Scaffold failure", "Struck-by object"],
    "Z5": ["Forklift collision", "Manual handling injury", "Slip/Fall"],
    "Z6": ["Electric shock", "Arc flash", "Cable trip"],
}

# Equipment: (base utilisation, fuel L/h, cost BDT/h, heavy-use milestones or None=always)
EQUIPMENT_PROFILE = {
    "Tower Crane":    (0.80, 28, 6500, ["Column & Beam Casting", "Slab Casting", "Scaffolding Setup",
                                         "Electrical Conduit", "Brickwork & Finishing"]),
    "Excavator":      (0.85, 22, 5200, ["Site Clearing", "Excavation", "Foundation Work"]),
    "Concrete Mixer": (0.80, 9,  2200, ["Foundation Work", "Column & Beam Casting", "Slab Casting"]),
    "Bulldozer":      (0.85, 30, 5800, ["Site Clearing", "Excavation"]),
    "Forklift":       (0.60, 6,  1500, ["Foundation Work", "Column & Beam Casting",
                                         "Scaffolding Setup", "Brickwork & Finishing"]),
    "Generator":      (0.90, 12, 1800, None),
    "Scaffold Lift":  (0.80, 5,  1400, ["Scaffolding Setup", "Slab Casting",
                                         "Electrical Conduit", "Brickwork & Finishing"]),
    "Dump Truck":     (0.80, 20, 3500, ["Site Clearing", "Excavation", "Foundation Work"]),
}

BASE_DAILY_COST = {"Labor": 180_000, "Materials": 320_000, "Equipment": 120_000, "Overheads": 60_000}


# ======================================================================
# 1. Weather and zone activity (drive everything else)
# ======================================================================
def build_weather() -> np.ndarray:
    """Daily rainfall (mm). Dry in Jan-Mar, monsoon builds up towards June."""
    p_rain = 0.03 + 0.55 * (DAY_INDEX / N_DAYS) ** 2
    rainy = rng.random(N_DAYS) < p_rain
    return np.where(rainy, rng.gamma(2.0, 8.0, N_DAYS), 0.0).round(1)


def build_activity() -> np.ndarray:
    """Activity level per day per zone (0-1.1), driven by the milestone schedule."""
    activity = np.full((N_DAYS, N_ZONES), 0.15)
    for name, start, dur in cfg.MILESTONES:
        for code in MILESTONE_ZONES[name]:
            activity[start:start + dur, CODE_IDX[code]] = 1.0
    return np.clip(activity * rng.uniform(0.7, 1.1, activity.shape), 0, 1.1)


# ======================================================================
# 2. IoT safety sensor logs (hourly, per zone)
# ======================================================================
def generate_sensor_logs(activity: np.ndarray, rain_mm: np.ndarray):
    hours = np.arange(24)
    work_hour = np.where((hours >= 8) & (hours <= 16), 1.0,
                         np.where((hours == 7) | (hours == 17), 0.5, 0.05))
    day_factor = np.where(IS_FRIDAY, 0.15, 1.0)

    shape = (N_DAYS, 24, N_ZONES)
    work = day_factor[:, None, None] * work_hour[None, :, None]        # (D,24,1)
    intensity = activity[:, None, :] * work                            # (D,24,Z)
    risk = ZONE_RISK[None, None, :]

    noise = 52 + 30 * intensity + 6 * risk * work + rng.normal(0, 2.5, shape)

    dust_mult = np.array([1.4, 1.0, 0.8, 0.9, 0.6, 0.5])[None, None, :]
    rain_damp = (1 - 0.5 * (rain_mm > 2))[:, None, None]
    dust = (35 + 110 * intensity * dust_mult) * rain_damp * rng.lognormal(0, 0.12, shape)

    vib = np.clip(0.3 + 6.5 * intensity * risk + rng.normal(0, 0.35, shape), 0.05, None)

    seasonal = (18 + 13 * DAY_INDEX / N_DAYS)[:, None, None]
    diurnal = 5 * np.sin(2 * np.pi * (hours - 9) / 24)[None, :, None]
    temp = seasonal + diurnal - 0.05 * rain_mm[:, None, None] + rng.normal(0, 0.8, shape)

    workers = rng.poisson(20 * intensity + 0.2)

    n_noise = np.clip((noise - 50) / 50, 0, 1)
    n_dust = np.clip(dust / 300, 0, 1)
    n_vib = np.clip(vib / 10, 0, 1)
    n_work = np.clip(workers / 30, 0, 1)
    hazard = np.clip(0.40 * risk + 0.25 * n_noise + 0.15 * n_dust + 0.10 * n_vib
                     + 0.10 * n_work + rng.normal(0, 0.02, shape), 0, 1)

    ts = START + pd.to_timedelta(np.arange(N_DAYS * 24), unit="h")
    df = pd.DataFrame({
        "timestamp": ts.repeat(N_ZONES),
        "zone": np.tile(ZONE_NAMES, N_DAYS * 24),
        "noise_db": noise.ravel().round(1),
        "dust_pm25": dust.ravel().round(1),
        "vibration_mm_s": vib.ravel().round(2),
        "temperature_c": temp.ravel().round(1),
        "rain_mm": np.repeat(rain_mm, 24 * N_ZONES),
        "active_workers": workers.ravel(),
        "hazard_index": hazard.ravel().round(3),
    })

    clean_hazard = hazard.copy()          # kept for incidents / milestones (ground truth)
    df = _inject_sensor_faults(df)
    return df, clean_hazard


def _inject_sensor_faults(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    sensor_cols = ["noise_db", "dust_pm25", "vibration_mm_s", "temperature_c"]

    # random missing readings (~3 % per sensor, ~1.5 % hazard index)
    for col in sensor_cols:
        df.loc[rng.random(n) < 0.03, col] = np.nan
    df.loc[rng.random(n) < 0.015, "hazard_index"] = np.nan

    # sensor outage blocks: one zone goes silent for 6-30 hours
    for _ in range(14):
        zone_i = int(rng.integers(N_ZONES))
        start_t = int(rng.integers(0, N_DAYS * 24 - 40))
        length = int(rng.integers(6, 31))
        rows = np.arange(start_t, start_t + length) * N_ZONES + zone_i
        df.loc[rows, ["noise_db", "dust_pm25", "vibration_mm_s"]] = np.nan

    # sensor spikes / malfunction outliers (~0.4 %)
    idx = np.flatnonzero(rng.random(n) < 0.004)
    kinds = rng.integers(0, 3, size=len(idx))
    i0, i1, i2 = idx[kinds == 0], idx[kinds == 1], idx[kinds == 2]
    df.loc[i0, "noise_db"] = rng.uniform(120, 160, len(i0))
    df.loc[i1, "dust_pm25"] = df.loc[i1, "dust_pm25"] * rng.uniform(4, 8, len(i1))
    df.loc[i2, "vibration_mm_s"] = rng.uniform(15, 30, len(i2))

    # duplicated rows (logger re-sent packets)
    dups = df.sample(n=60, random_state=cfg.SEED)
    df = pd.concat([df, dups]).sort_index(kind="stable").reset_index(drop=True)
    return df


# ======================================================================
# 3. Worker GPS movement (15-minute pings, noisy)
# ======================================================================
def generate_worker_gps(activity: np.ndarray) -> pd.DataFrame:
    n_workers = 40
    worker_ids = [f"W{i + 1:03d}" for i in range(n_workers)]
    worker_contractor = [CONTRACTOR_NAMES[i % len(CONTRACTOR_NAMES)] for i in range(n_workers)]
    bounds = np.array([[z["x0"], z["y0"], z["x1"], z["y1"]] for z in cfg.ZONES.values()])
    readings = 32                                    # 08:00 - 15:45, every 15 min
    half = readings // 2

    day_l, wid_l, zone_l, x_l, y_l = [], [], [], [], []
    for d in range(N_DAYS):
        if IS_FRIDAY[d]:
            continue
        p = activity[d] / activity[d].sum()
        for w in range(n_workers):
            if rng.random() > 0.92:                  # absent
                continue
            z_am, z_pm = rng.choice(N_ZONES, size=2, p=p)
            xs, ys = [], []
            for z in (z_am, z_pm):
                x0, y0, x1, y1 = bounds[z]
                start = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                path = start + np.cumsum(rng.normal(0, 2.0, (half, 2)), axis=0)
                xs.append(np.clip(path[:, 0], x0, x1))
                ys.append(np.clip(path[:, 1], y0, y1))
            day_l.append(np.full(readings, d))
            wid_l.append(np.full(readings, w))
            zone_l.append(np.repeat([z_am, z_pm], half))
            x_l.append(np.concatenate(xs))
            y_l.append(np.concatenate(ys))

    day_arr = np.concatenate(day_l)
    wid_arr = np.concatenate(wid_l)
    zone_arr = np.concatenate(zone_l)
    x_true = np.concatenate(x_l)
    y_true = np.concatenate(y_l)
    n = len(day_arr)

    # GPS noise: small jitter + occasional large spikes + dropouts
    x_obs = x_true + rng.normal(0, 1.5, n)
    y_obs = y_true + rng.normal(0, 1.5, n)
    spike = rng.random(n) < 0.015
    mag = rng.uniform(40, 250, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    x_obs = x_obs + spike * mag * np.cos(ang)
    y_obs = y_obs + spike * mag * np.sin(ang)
    accuracy = np.where(spike, rng.uniform(25, 80, n), 1.0 + rng.gamma(2.0, 1.5, n))
    miss = rng.random(n) < 0.01
    x_obs[miss] = np.nan
    y_obs[miss] = np.nan

    minutes = np.tile(480 + np.arange(readings) * 15, n // readings)
    ts = DATES[day_arr] + pd.to_timedelta(minutes, unit="m")

    df = pd.DataFrame({
        "timestamp": ts,
        "worker_id": np.array(worker_ids)[wid_arr],
        "contractor": np.array(worker_contractor)[wid_arr],
        "assigned_zone": np.array(ZONE_NAMES)[zone_arr],
        "x_m": x_obs.round(2),
        "y_m": y_obs.round(2),
        "gps_accuracy_m": accuracy.round(1),
    })
    return df.sort_values(["timestamp", "worker_id"]).reset_index(drop=True)


# ======================================================================
# 4. Daily budget (planned vs actual, per contractor and cost category)
# ======================================================================
def generate_budget(activity: np.ndarray, rain_mm: np.ndarray):
    categories = list(BASE_DAILY_COST.keys())
    idx = pd.MultiIndex.from_product(
        [DATES, CONTRACTOR_NAMES, categories], names=["date", "contractor", "category"]
    ).to_frame(index=False)
    n = len(idx)
    per_day = len(CONTRACTOR_NAMES) * len(categories)
    d_idx = np.repeat(DAY_INDEX, per_day)

    overall = np.clip(0.35 + 0.9 * activity.mean(axis=1), 0.3, 1.4)
    is_labor = (idx["category"] == "Labor").to_numpy()
    is_material = (idx["category"] == "Materials").to_numpy()
    fri_factor = np.where(IS_FRIDAY[d_idx], np.where(is_labor, 0.2, 0.5), 1.0)

    base = idx["category"].map(BASE_DAILY_COST).to_numpy()
    planned = base * overall[d_idx] * fri_factor * rng.lognormal(0, 0.05, n)

    eff = idx["contractor"].map(dict(zip(CONTRACTOR_NAMES, EFFICIENCY))).to_numpy()
    rain_flag = rain_mm[d_idx] > 2
    overrun_mean = 0.03 + 0.5 * (1 - eff) + np.where(is_material, 0.06 * rain_flag, 0.0)
    actual = planned * (1 + rng.normal(overrun_mean, 0.07))

    # daily overrun per contractor (clean) used later for milestone tasks
    tmp = pd.DataFrame({"d": d_idx, "c": idx["contractor"].to_numpy(), "p": planned, "a": actual})
    g = tmp.groupby(["d", "c"])[["p", "a"]].sum()
    g["o"] = g["a"] / g["p"] - 1
    overrun_dc = g["o"].unstack("c")[CONTRACTOR_NAMES].to_numpy()

    # data-entry problems: decimal slips (x10 or /10) and missing actuals
    slip = rng.random(n) < 0.005
    actual = np.where(slip, actual * rng.choice([10.0, 0.1], size=n), actual)
    actual[rng.random(n) < 0.015] = np.nan

    idx["planned_cost_bdt"] = planned.round(0)
    idx["actual_cost_bdt"] = np.round(actual, 0)
    return idx, overrun_dc


# ======================================================================
# 5. Equipment utilisation (daily, per machine)
# ======================================================================
def generate_equipment():
    frames = []
    breakdown_day = np.zeros(N_DAYS)

    for name, (util, fuel_rate, cost_hr, phases) in EQUIPMENT_PROFILE.items():
        active = np.zeros(N_DAYS, dtype=bool)
        if phases is None:
            active[:] = True
        else:
            for m_name, start, dur in cfg.MILESTONES:
                if m_name in phases:
                    active[start:start + dur] = True
        phase_factor = np.where(active, 1.0, 0.2) * np.where(IS_FRIDAY, 0.1, 1.0)

        breakdown = np.where(rng.random(N_DAYS) < 0.06,
                             np.minimum(rng.exponential(2.5, N_DAYS), 6.0), 0.0)
        hours_used = np.clip(10 * util * phase_factor + rng.normal(0, 0.9, N_DAYS),
                             0, 10 - breakdown)
        idle = 10 - hours_used - breakdown
        fuel = hours_used * fuel_rate * rng.normal(1, 0.1, N_DAYS)
        load = np.clip(rng.normal(55 + 25 * phase_factor, 8), 20, 100)
        maint = (rng.random(N_DAYS) < 0.04).astype(int)
        cost = hours_used * cost_hr + maint * 35_000

        breakdown_day += breakdown
        frames.append(pd.DataFrame({
            "date": DATES,
            "equipment": name,
            "hours_used": hours_used.round(2),
            "idle_hours": idle.round(2),
            "breakdown_hours": breakdown.round(2),
            "utilization_pct": (hours_used / 10 * 100).round(1),
            "fuel_liters": fuel.round(1),
            "load_factor_pct": load.round(1),
            "maintenance_events": maint,
            "operating_cost_bdt": cost.round(0),
        }))

    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    df.loc[rng.random(n) < 0.02, "fuel_liters"] = np.nan                 # missing fuel logs
    spike = np.flatnonzero(rng.random(n) < 0.005)                         # meter errors
    df.loc[spike, "fuel_liters"] = df.loc[spike, "fuel_liters"] * 6
    return df.sort_values(["date", "equipment"]).reset_index(drop=True), breakdown_day


# ======================================================================
# 6. Safety incidents (more likely in high-hazard hours, under-reported)
# ======================================================================
def generate_incidents(hazard: np.ndarray, n_inc: int = 260) -> pd.DataFrame:
    flat = hazard.reshape(-1)                      # same order as sensor rows
    w = flat ** 3
    w = w / w.sum()
    rows = rng.choice(flat.size, size=n_inc, replace=False, p=w)

    day_i = rows // (24 * N_ZONES)
    hour_i = (rows // N_ZONES) % 24
    zone_i = rows % N_ZONES
    ts = (START + pd.to_timedelta(day_i * 24 + hour_i, unit="h")
          + pd.to_timedelta(rng.integers(0, 60, n_inc), unit="m"))

    cw = (1 - SAFETY) + 0.2
    contractor_i = rng.choice(len(CONTRACTOR_NAMES), size=n_inc, p=cw / cw.sum())
    sc = SAFETY[contractor_i]

    risk = ZONE_RISK[zone_i]
    p_crit = 0.02 + 0.06 * risk
    p_major = 0.08 + 0.12 * risk
    p_minor = 0.30
    u = rng.random(n_inc)
    sev = np.where(u < p_crit, "Critical",
          np.where(u < p_crit + p_major, "Major",
          np.where(u < p_crit + p_major + p_minor, "Minor", "Near-miss")))

    # Reporting bias: near-misses are reported far less by low-safety-culture contractors
    p_rep = np.select(
        [sev == "Near-miss", sev == "Minor", sev == "Major"],
        [0.30 + 0.60 * sc, 0.70 + 0.28 * sc, np.minimum(0.93 + 0.06 * sc, 0.995)],
        default=0.99,
    )
    reported = rng.random(n_inc) < p_rep

    zone_codes = [ZONE_NAMES[i].split("-")[0] for i in zone_i]
    types = [rng.choice(INCIDENT_TYPES[c]) for c in zone_codes]

    injured = np.select(
        [sev == "Near-miss", sev == "Minor", sev == "Major"],
        [np.zeros(n_inc, dtype=int), np.ones(n_inc, dtype=int), 1 + rng.poisson(1.0, n_inc)],
        default=1 + rng.poisson(1.5, n_inc),
    )
    cost_med = {"Near-miss": 5_000, "Minor": 25_000, "Major": 250_000, "Critical": 1_500_000}
    cost = pd.Series(sev).map(cost_med).to_numpy() * rng.lognormal(0, 0.4, n_inc)

    mean_delay = np.select(
        [sev == "Near-miss", sev == "Minor", sev == "Major"],
        [(1 - sc) * 72 + 2, (1 - sc) * 36 + 1, (1 - sc) * 12 + 0.5],
        default=2.0,
    )
    delay = np.where(reported, rng.exponential(mean_delay), np.nan)
    cost = np.where(rng.random(n_inc) < 0.03, np.nan, cost)

    df = pd.DataFrame({
        "timestamp": ts,
        "zone": np.array(ZONE_NAMES)[zone_i],
        "contractor": np.array(CONTRACTOR_NAMES)[contractor_i],
        "incident_type": types,
        "severity": sev,
        "injured_workers": injured,
        "estimated_cost_bdt": np.round(cost, 0),
        "reported_to_hse": reported.astype(int),
        "reporting_delay_hours": np.round(delay, 1),
    }).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "incident_id", [f"INC-{i + 1:04d}" for i in range(len(df))])
    return df


# ======================================================================
# 7. Milestone tasks (planned vs actual, with delay drivers)
# ======================================================================
def generate_tasks(hazard, rain_mm, breakdown_day, incidents, overrun_dc,
                   tasks_per_milestone: int = 10) -> pd.DataFrame:
    zone_index = {z: i for i, z in enumerate(ZONE_NAMES)}
    inc_day = (incidents["timestamp"] - START).dt.days.to_numpy()
    inc_zone = incidents["zone"].map(zone_index).to_numpy()
    daily_hazard = hazard.mean(axis=1)             # (days, zones)

    def fmt(day_offset: int) -> str:
        return (START + pd.Timedelta(days=int(day_offset))).strftime("%Y-%m-%d")

    rows = []
    for mi, (name, start, dur) in enumerate(cfg.MILESTONES):
        for k in range(tasks_per_milestone):
            z = CODE_IDX[str(rng.choice(MILESTONE_ZONES[name]))]
            c = int(rng.integers(len(CONTRACTOR_NAMES)))
            ps = start + int(rng.integers(0, max(2, dur // 3)))
            pdur = int(np.clip(round(dur * rng.uniform(0.4, 0.9)), 3, dur))
            pe = ps + pdur
            win = slice(ps, min(pe, N_DAYS))

            rain_days = int((rain_mm[win] > 2).sum())
            brk = float(breakdown_day[win].sum())
            n_inc = int(((inc_zone == z) & (inc_day >= ps) & (inc_day < pe)).sum())
            hz = float(daily_hazard[win, z].mean())
            overrun = float(overrun_dc[win, c].mean())

            delay = (0.30 * rain_days + 0.05 * brk + 1.1 * n_inc
                     + 14 * (1 - EFFICIENCY[c]) + 6 * hz + rng.normal(0, 1.5))
            delay_days = int(round(max(-2, delay)))
            slip = int(np.clip(round(rng.normal(1, 1.5)), 0, 5))
            a_start = ps + slip
            a_end = max(pe + delay_days, a_start + 1)
            completion = float(np.clip((N_DAYS - a_start) / (a_end - a_start) * 100, 0, 100))

            rows.append({
                "task_id": f"M{mi + 1}-T{k + 1:02d}",
                "milestone": name,
                "zone": ZONE_NAMES[z],
                "contractor": CONTRACTOR_NAMES[c],
                "contractor_efficiency": EFFICIENCY[c],
                "planned_start": fmt(ps),
                "planned_end": fmt(pe),
                "actual_start": fmt(a_start),
                "actual_end": fmt(a_end),
                "delay_days": delay_days,
                "rain_days": rain_days,
                "equipment_breakdown_hours": round(brk, 1),
                "incident_count": n_inc,
                "avg_hazard_index": round(hz, 3),
                "cost_overrun_pct": round(overrun * 100, 2),
                "completion_pct": round(completion, 1),
            })
    return pd.DataFrame(rows)


# ======================================================================
# Main
# ======================================================================
def main() -> None:
    cfg.ensure_dirs()

    rain = build_weather()
    activity = build_activity()

    sensors, hazard = generate_sensor_logs(activity, rain)
    gps = generate_worker_gps(activity)
    budget, overrun_dc = generate_budget(activity, rain)
    equipment, breakdown_day = generate_equipment()
    incidents = generate_incidents(hazard)
    tasks = generate_tasks(hazard, rain, breakdown_day, incidents, overrun_dc)
    weather = pd.DataFrame({"date": DATES, "rain_mm": rain})

    outputs = {
        "sensor_logs.csv": sensors,
        "worker_gps.csv": gps,
        "daily_budget.csv": budget,
        "equipment_usage.csv": equipment,
        "incidents.csv": incidents,
        "milestone_tasks.csv": tasks,
        "daily_weather.csv": weather,
    }

    print(f"Seed (roll number): {cfg.SEED}\n")
    print(f"{'file':<22}{'rows':>9}{'cols':>6}{'missing cells':>16}")
    print("-" * 53)
    for fname, df in outputs.items():
        df.to_csv(cfg.RAW_DIR / fname, index=False)
        print(f"{fname:<22}{len(df):>9,}{df.shape[1]:>6}{int(df.isna().sum().sum()):>16,}")
    print(f"\nSaved to: {cfg.RAW_DIR}")


if __name__ == "__main__":
    main()