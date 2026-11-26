"""
stage2_static_vis.py
Stage 2: Advanced Static and Multi-Dimensional Visualization
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14 - Construction Site Safety & Cost Visualizer

Figures produced (saved as PNG + PDF in figures/):
  1. stage2_hazard_heatmaps      : site hazard heatmaps by zone (hour of day, month)
  2. stage2_correlation_heatmap  : correlation of daily safety, cost and equipment variables
  3. stage2_cost_variance_boxplots : cost variance box plots (contractor, cost category)
  4. stage2_equipment_parallel   : multi-dimensional equipment utilization (parallel coordinates)
  5. stage2_sensor_violins       : noise and vibration distributions per zone (violin plots)

Run:  python src/stage2_static_vis.py      (run stage1_preprocessing.py first)
"""
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config as cfg

sns.set_theme(style="whitegrid", context="notebook")
ZONE_ORDER = list(cfg.ZONES.keys())
CONTRACTOR_ORDER = list(cfg.CONTRACTORS.keys())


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
    budget = pd.read_csv(p / "daily_budget_clean.csv", parse_dates=["date"])
    equipment = pd.read_csv(p / "equipment_usage_clean.csv", parse_dates=["date"])
    master = pd.read_csv(p / "cleaned_data.csv", parse_dates=["date"])
    return sensors, budget, equipment, master


# ======================================================================
# Figure 1: Site hazard heatmaps by zone
# ======================================================================
def fig_hazard_heatmaps(sensors: pd.DataFrame) -> pd.DataFrame:
    df = sensors.copy()
    df["month"] = df["timestamp"].dt.strftime("%Y-%m")

    by_hour = df.pivot_table(index="zone", columns="hour",
                             values="hazard_index", aggfunc="mean").reindex(ZONE_ORDER)
    by_month = df.pivot_table(index="zone", columns="month",
                              values="hazard_index", aggfunc="mean").reindex(ZONE_ORDER)
    vmin = min(by_hour.min().min(), by_month.min().min())
    vmax = max(by_hour.max().max(), by_month.max().max())

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5),
                             gridspec_kw={"width_ratios": [2.4, 1]})
    sns.heatmap(by_hour, ax=axes[0], cmap="magma_r", vmin=vmin, vmax=vmax,
                linewidths=0.3, cbar_kws={"label": "Mean hazard index (0-1)"})
    axes[0].set_title("Hazard Index by Zone and Hour of Day")
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("")

    sns.heatmap(by_month, ax=axes[1], cmap="magma_r", vmin=vmin, vmax=vmax,
                annot=True, fmt=".2f", linewidths=0.5, cbar_kws={"label": "Mean hazard index (0-1)"})
    axes[1].set_title("Hazard Index by Zone and Month")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])
    fig.suptitle("Construction Site Hazard Heatmaps", fontsize=14, fontweight="bold")
    save_fig(fig, "stage2_hazard_heatmaps")
    return by_hour


# ======================================================================
# Figure 2: Correlation heatmap
# ======================================================================
def fig_correlation(master: pd.DataFrame) -> None:
    labels = {
        "rain_mm": "Rain (mm)",
        "avg_noise_db": "Avg noise (dB)",
        "avg_dust_pm25": "Avg dust PM2.5",
        "max_vibration_mm_s": "Max vibration",
        "avg_temperature_c": "Avg temp (C)",
        "avg_hazard_index": "Avg hazard index",
        "worker_hours": "Worker hours",
        "hazard_alert_hours": "Hazard alert hours",
        "incidents": "Incidents",
        "injured_workers": "Injured workers",
        "actual_cost_bdt": "Actual cost (BDT)",
        "variance_pct": "Cost variance (%)",
        "equip_hours_used": "Equipment hours",
        "equip_breakdown_hours": "Breakdown hours",
        "avg_equip_utilization_pct": "Equip utilization (%)",
        "fuel_liters": "Fuel (L)",
    }
    corr = master[list(labels)].rename(columns=labels).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(12, 9.5))
    sns.heatmap(corr, mask=mask, cmap="vlag", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7.5},
                linewidths=0.5, cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set_title("Correlation of Daily Safety, Cost and Equipment Variables",
                 fontsize=13, fontweight="bold")
    save_fig(fig, "stage2_correlation_heatmap")


# ======================================================================
# Figure 3: Cost variance box plots
# ======================================================================
def fig_cost_boxplots(budget: pd.DataFrame) -> pd.DataFrame:
    daily = (budget.groupby(["date", "contractor"])[["planned_cost_bdt", "actual_cost_bdt"]]
             .sum().reset_index())
    daily["variance_pct"] = (daily["actual_cost_bdt"] / daily["planned_cost_bdt"] - 1) * 100

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.boxplot(data=daily, x="contractor", y="variance_pct", order=CONTRACTOR_ORDER,
                hue="contractor", palette="colorblind", legend=False,
                flierprops={"markersize": 3, "alpha": 0.5}, ax=axes[0])
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Daily Total Cost Variance by Contractor")
    axes[0].set_xlabel("Contractor")
    axes[0].set_ylabel("Cost variance (% over / under plan)")

    sns.boxplot(data=budget, x="category", y="cost_variance_pct",
                hue="contractor", hue_order=CONTRACTOR_ORDER, palette="colorblind",
                flierprops={"markersize": 2, "alpha": 0.4}, ax=axes[1])
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Cost Variance by Category and Contractor")
    axes[1].set_xlabel("Cost category")
    axes[1].set_ylabel("Cost variance (%)")
    axes[1].legend(title="Contractor", fontsize=8, loc="upper right")
    fig.suptitle("Cost Variance Box Plots", fontsize=14, fontweight="bold")
    save_fig(fig, "stage2_cost_variance_boxplots")
    return daily


# ======================================================================
# Figure 4: Equipment utilization parallel coordinates
# ======================================================================
def fig_equipment_parallel(equipment: pd.DataFrame) -> None:
    metrics = {
        "utilization_pct": "Utilization (%)",
        "idle_hours": "Idle hours / day",
        "breakdown_hours": "Breakdown hours / day",
        "fuel_liters": "Fuel (L) / day",
        "load_factor_pct": "Load factor (%)",
        "operating_cost_bdt": "Operating cost (BDT) / day",
    }
    df = equipment.copy()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    agg = df.groupby(["equipment", "month"])[list(metrics)].mean().reset_index()

    # min-max normalization so all axes share the 0-1 range
    norm = agg[list(metrics)].apply(lambda s: (s - s.min()) / (s.max() - s.min()))
    palette = dict(zip(cfg.EQUIPMENT, sns.color_palette("colorblind", len(cfg.EQUIPMENT))))
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(13, 6.5))
    for xi in x:
        ax.axvline(xi, color="grey", linewidth=0.8, zorder=0)
    for eq in cfg.EQUIPMENT:
        rows = norm[agg["equipment"] == eq]
        for _, r in rows.iterrows():                       # one thin line per month
            ax.plot(x, r.values, color=palette[eq], alpha=0.25, linewidth=1)
        ax.plot(x, rows.mean().values, color=palette[eq], linewidth=2.8,
                marker="o", label=eq)                      # bold line = equipment average
    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.values()), fontsize=9)
    ax.set_ylabel("Normalized value (0-1)")
    ax.set_title("Equipment Utilization: Parallel Coordinates "
                 "(thin = monthly, bold = average)", fontsize=13, fontweight="bold")
    ax.legend(title="Equipment", bbox_to_anchor=(1.01, 1), loc="upper left")
    save_fig(fig, "stage2_equipment_parallel")


# ======================================================================
# Figure 5: Sensor violin plots
# ======================================================================
def fig_sensor_violins(sensors: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, col, title in ((axes[0], "noise_db", "Noise level (dB)"),
                           (axes[1], "vibration_mm_s", "Vibration (mm/s)")):
        sns.violinplot(data=sensors, x="zone", y=col, order=ZONE_ORDER, hue="zone",
                       palette="colorblind", legend=False, cut=0, inner="quartile", ax=ax)
        ax.set_title(f"{title} Distribution by Zone")
        ax.set_xlabel("")
        ax.set_ylabel(title)
        ax.tick_params(axis="x", rotation=25)
    axes[0].axhline(cfg.NOISE_DB_LIMIT, color="red", linestyle="--", linewidth=1,
                    label=f"Limit {cfg.NOISE_DB_LIMIT} dB")
    axes[0].legend()
    axes[1].axhline(cfg.VIBRATION_LIMIT, color="red", linestyle="--", linewidth=1,
                    label=f"Limit {cfg.VIBRATION_LIMIT} mm/s")
    axes[1].legend()
    fig.suptitle("Sensor Distributions per Zone (violin plots)", fontsize=14, fontweight="bold")
    save_fig(fig, "stage2_sensor_violins")


# ======================================================================
# Key findings (useful for the report and the viva)
# ======================================================================
def print_findings(by_hour, daily_cost, sensors, equipment) -> None:
    print("\nKEY FINDINGS")
    zone_mean = sensors.groupby("zone")["hazard_index"].mean().sort_values(ascending=False)
    print(f"  Highest-hazard zone     : {zone_mean.index[0]} ({zone_mean.iloc[0]:.3f})")
    print(f"  Lowest-hazard zone      : {zone_mean.index[-1]} ({zone_mean.iloc[-1]:.3f})")
    print(f"  Peak hazard hour (site) : {int(by_hour.mean().idxmax()):02d}:00")
    med = daily_cost.groupby("contractor")["variance_pct"].median().sort_values(ascending=False)
    print(f"  Highest median overrun  : {med.index[0]} ({med.iloc[0]:.1f} %)")
    print(f"  Lowest median overrun   : {med.index[-1]} ({med.iloc[-1]:.1f} %)")
    util = equipment.groupby("equipment")["utilization_pct"].mean().sort_values(ascending=False)
    print(f"  Most utilized equipment : {util.index[0]} ({util.iloc[0]:.1f} %)")
    print(f"  Least utilized equipment: {util.index[-1]} ({util.iloc[-1]:.1f} %)")


# ======================================================================
# Main
# ======================================================================
def main() -> None:
    cfg.ensure_dirs()
    print("=" * 60)
    print("STAGE 2: STATIC & MULTI-DIMENSIONAL VISUALIZATION")
    print("=" * 60)
    sensors, budget, equipment, master = load_data()

    by_hour = fig_hazard_heatmaps(sensors)
    fig_correlation(master)
    daily_cost = fig_cost_boxplots(budget)
    fig_equipment_parallel(equipment)
    fig_sensor_violins(sensors)

    print_findings(by_hour, daily_cost, sensors, equipment)
    print("\nStage 2 complete. Figures saved to figures/")


if __name__ == "__main__":
    main()