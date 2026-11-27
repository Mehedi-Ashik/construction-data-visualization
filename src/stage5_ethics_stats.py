"""
stage5_ethics_stats.py
Stage 5: Data Ethics, Bias Audit and Statistical Analytics
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14 - Construction Site Safety & Cost Visualizer

Part A  Safety-incident reporting bias audit
          - reporting rate by contractor and severity, chi-square tests, ANOVA / Kruskal
          - "what the register shows" vs "what really happened"
Part B  Visual-integrity audit
          - truncated-axis demonstration with exaggeration (lie) factor
          - colour-blind accessibility audit (CVD simulation, CIELAB distance, WCAG contrast)
          - dashboard audit checklist
Part C  Statistical analytics
          - correlation tests (Pearson / Spearman), one-way ANOVA + Tukey on cost overrun
          - multi-variable OLS regression of milestone-task delay (VIF, residual diagnostics)

Outputs
  figures/stage5_*.png / .pdf
  data/processed/stage5_statistical_tests.csv, stage5_regression_coefficients.csv,
                 stage5_colour_audit.csv, stage5_visual_audit_checklist.csv
  report/stage5_regression_summary.txt

Run:  python src/stage5_ethics_stats.py      (run stage1 first)
"""
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor

import config as cfg

sns.set_theme(style="whitegrid", context="notebook")

CONTRACTOR_ORDER = list(cfg.CONTRACTORS.keys())
SEV_ORDER = ["Near-miss", "Minor", "Major", "Critical"]
RED, AMBER, GREEN = "#D55E00", "#E69F00", "#009E73"
SEV_COLORS = {"Near-miss": "#56B4E9", "Minor": "#E69F00", "Major": "#D55E00", "Critical": "#CC79A7"}
CONTRACTOR_COLORS = dict(zip(CONTRACTOR_ORDER, ["#0072B2", "#D55E00", "#009E73", "#E69F00"]))
PREDICTORS = ["rain_days", "equipment_breakdown_hours", "incident_count",
              "avg_hazard_index", "contractor_efficiency"]
PRED_LABELS = {"rain_days": "Rain days", "equipment_breakdown_hours": "Equipment breakdown (h)",
               "incident_count": "Incidents in task window", "avg_hazard_index": "Mean hazard index",
               "contractor_efficiency": "Contractor efficiency"}

TESTS = []                                  # rows of the statistical test table


# ======================================================================
# Helpers
# ======================================================================
def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=200)
    fig.savefig(cfg.FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"  saved: {name}.png / .pdf")


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def add_test(name: str, statistic: float, p: float, effect: str = "") -> None:
    verdict = "Significant (p < 0.05)" if p < 0.05 else "Not significant"
    TESTS.append({"test": name, "statistic": round(float(statistic), 4),
                  "p_value": float(p), "effect_size": effect, "conclusion": verdict})
    print(f"  {name:<58} stat={statistic:>9.3f}  p={fmt_p(p):>9}  {effect}  -> {verdict}")


def load_data():
    p = cfg.PROCESSED_DIR
    incidents = pd.read_csv(p / "incidents_clean.csv", parse_dates=["timestamp", "date"])
    tasks = pd.read_csv(p / "milestone_tasks_clean.csv",
                        parse_dates=["planned_start", "planned_end", "actual_start", "actual_end"])
    budget = pd.read_csv(p / "daily_budget_clean.csv", parse_dates=["date"])
    master = pd.read_csv(p / "cleaned_data.csv", parse_dates=["date"])
    return incidents, tasks, budget, master


def chi_square(ct: pd.DataFrame):
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return chi2, p, v


# ======================================================================
# PART A: Incident reporting bias
# ======================================================================
def part_a_reporting(inc: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("PART A: INCIDENT REPORTING BIAS AUDIT")
    print("=" * 60)

    rate = (inc.groupby(["contractor", "severity"])["reported_to_hse"].mean() * 100) \
        .unstack("severity").reindex(index=CONTRACTOR_ORDER, columns=SEV_ORDER)
    counts = inc.groupby("contractor")["reported_to_hse"].agg(total="size", reported="sum") \
        .reindex(CONTRACTOR_ORDER)
    counts["unreported"] = counts["total"] - counts["reported"]
    counts["rate_pct"] = counts["reported"] / counts["total"] * 100

    print("\nReporting rate (%) by contractor and severity:")
    print(rate.round(1).to_string())
    print("\nIncidents per contractor (reported vs real):")
    print(counts.round(1).to_string())

    print("\nTests:")
    ct_all = pd.crosstab(inc["contractor"], inc["reported_to_hse"])
    chi2, p, v = chi_square(ct_all)
    add_test("Chi-square: reported vs contractor (all incidents)", chi2, p, f"Cramer V={v:.2f}")

    nm = inc[inc["severity"] == "Near-miss"]
    chi2, p, v = chi_square(pd.crosstab(nm["contractor"], nm["reported_to_hse"]))
    add_test("Chi-square: reported vs contractor (near-misses)", chi2, p, f"Cramer V={v:.2f}")

    rep = inc[inc["reported_to_hse"] == 1].dropna(subset=["reporting_delay_hours"])
    groups = [g["reporting_delay_hours"].to_numpy() for _, g in rep.groupby("contractor")]
    f, p = stats.f_oneway(*groups)
    add_test("ANOVA: reporting delay (h) across contractors", f, p)
    h, p = stats.kruskal(*groups)
    add_test("Kruskal-Wallis: reporting delay (h) across contractors", h, p)

    # --- figure ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    rate.T.plot(kind="bar", ax=axes[0], color=[CONTRACTOR_COLORS[c] for c in CONTRACTOR_ORDER],
                width=0.8, edgecolor="white")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Reported to HSE (%)")
    axes[0].set_xlabel("Severity")
    axes[0].set_title("Reporting Rate by Severity and Contractor")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Contractor", fontsize=8)

    x = np.arange(len(counts))
    axes[1].bar(x, counts["reported"], color=[CONTRACTOR_COLORS[c] for c in CONTRACTOR_ORDER],
                label="Reported (visible in register)")
    axes[1].bar(x, counts["unreported"], bottom=counts["reported"], facecolor="white",
                edgecolor="#444444", hatch="//", label="Unreported (invisible)")
    for xi, (_, r) in zip(x, counts.iterrows()):
        axes[1].text(xi, r["total"] + 1, f"{r['rate_pct']:.0f}% reported", ha="center", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CONTRACTOR_ORDER, rotation=15)
    axes[1].set_ylabel("Number of incidents")
    axes[1].set_title("What the Register Shows vs What Happened")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].set_ylim(0, counts["total"].max() * 1.15)

    sns.boxplot(data=rep, x="contractor", y="reporting_delay_hours", order=CONTRACTOR_ORDER,
                hue="contractor", palette=CONTRACTOR_COLORS, legend=False,
                flierprops={"markersize": 3, "alpha": 0.5}, ax=axes[2])
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Reporting delay (hours)")
    axes[2].set_title("Reporting Delay of Reported Incidents")
    axes[2].tick_params(axis="x", rotation=15)
    fig.suptitle("Safety Incident Reporting Bias Audit", fontsize=14, fontweight="bold")
    save_fig(fig, "stage5_reporting_bias")
    return counts


# ======================================================================
# PART B1: Truncated axis demonstration
# ======================================================================
def part_b_misleading_axis(budget: pd.DataFrame):
    print("\n" + "=" * 60)
    print("PART B: VISUAL INTEGRITY AUDIT")
    print("=" * 60)
    s = budget.groupby("contractor").agg(p=("planned_cost_bdt", "sum"),
                                         a=("actual_cost_bdt", "sum")).reindex(CONTRACTOR_ORDER)
    over = (s["a"] / s["p"] - 1) * 100
    vmin, vmax = over.min(), over.max()
    lo = vmin - 0.5
    visual_ratio = (vmax - lo) / (vmin - lo)
    data_ratio = vmax / vmin
    lie = visual_ratio / data_ratio

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = [CONTRACTOR_COLORS[c] for c in over.index]
    for ax, truncated in zip(axes, (True, False)):
        ax.bar(over.index, over.values, color=colors)
        for i, v in enumerate(over.values):
            ax.text(i, v + (0.15 if truncated else 0.4), f"{v:.1f}%", ha="center", fontweight="bold")
        ax.set_ylabel("Cost overrun above plan (%)")
        ax.tick_params(axis="x", rotation=15)
    axes[0].set_ylim(lo, vmax + 1)
    axes[0].set_title(f"MISLEADING: y-axis starts at {lo:.1f}%\n"
                      f"bar ratio looks like {visual_ratio:.1f}x", color="#B22222")
    axes[1].set_ylim(0, vmax * 1.2)
    axes[1].set_title(f"HONEST: y-axis starts at 0\nreal ratio is {data_ratio:.1f}x")
    fig.suptitle(f"Truncated Axis Audit: exaggeration factor = {lie:.1f}x "
                 f"(visual ratio / data ratio)", fontsize=13, fontweight="bold")
    save_fig(fig, "stage5_misleading_axis")

    print(f"\nTruncated-axis demo: visual ratio {visual_ratio:.2f}x vs real ratio "
          f"{data_ratio:.2f}x -> exaggeration factor {lie:.2f}x")
    return over, visual_ratio, data_ratio, lie


# ======================================================================
# PART B2: Colour accessibility audit
# ======================================================================
MACHADO = {   # Machado et al. (2009), severity 1.0, applied in linear RGB
    "Protanopia": np.array([[0.152286, 1.052583, -0.204868],
                            [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "Deuteranopia": np.array([[0.367322, 0.860646, -0.227968],
                              [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "Tritanopia": np.array([[1.255528, -0.076749, -0.178779],
                            [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
}
VISIONS = ["Normal", "Protanopia", "Deuteranopia", "Tritanopia"]
PALETTES = {
    "Naive traffic light": {"Safe": "#00B050", "Watch": "#FFC000", "Alert": "#FF0000"},
    "Dashboard status": {"Safe": GREEN, "Watch": AMBER, "Alert": RED},
    "Dashboard severity": SEV_COLORS,
    "Dashboard contractors": CONTRACTOR_COLORS,
}


def hex_to_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def simulate(rgb: np.ndarray, vision: str) -> np.ndarray:
    if vision == "Normal":
        return rgb
    out = np.clip(MACHADO[vision] @ to_linear(rgb), 0, 1)
    return np.clip(to_srgb(out), 0, 1)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = (m @ to_linear(rgb)) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def luminance(rgb: np.ndarray) -> float:
    lin = to_linear(rgb)
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(h1: str, h2: str) -> float:
    l1, l2 = sorted((luminance(hex_to_rgb(h1)), luminance(hex_to_rgb(h2))), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def min_pair(palette: dict, vision: str):
    labels = list(palette)
    labs = [to_lab(simulate(hex_to_rgb(palette[k]), vision)) for k in labels]
    best = (np.inf, "", "")
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            d = float(np.linalg.norm(labs[i] - labs[j]))
            if d < best[0]:
                best = (d, labels[i], labels[j])
    return best


def verdict(de: float) -> str:
    return "OK" if de >= 20 else ("MARGINAL" if de >= 10 else "POOR")


def part_b_colour_audit() -> pd.DataFrame:
    rows = []
    for name, pal in PALETTES.items():
        for vision in VISIONS:
            de, a, b = min_pair(pal, vision)
            rows.append({"check": "CVD distinguishability", "palette": name, "vision": vision,
                         "min_delta_e": round(de, 1), "closest_pair": f"{a} vs {b}",
                         "verdict": verdict(de)})
    for name in ("Naive traffic light", "Dashboard status"):
        for label, hx in PALETTES[name].items():
            for bg_name, bg in (("white", "#FFFFFF"), ("dark #0E1117", "#0E1117")):
                cr = contrast_ratio(hx, bg)
                rows.append({"check": "WCAG text contrast", "palette": name,
                             "vision": f"{label} text on {bg_name}",
                             "min_delta_e": round(cr, 2), "closest_pair": "ratio",
                             "verdict": "PASS AA" if cr >= 4.5 else ("PASS large text" if cr >= 3 else "FAIL")})
    audit = pd.DataFrame(rows)

    print("\nColour-blind audit (min CIELAB distance between palette colours; >=20 OK, 10-20 MARGINAL, <10 POOR):")
    cvd = audit[audit["check"] == "CVD distinguishability"]
    print(cvd.pivot(index="palette", columns="vision", values="min_delta_e")[VISIONS].to_string())
    poor = cvd[cvd["verdict"] != "OK"]
    for _, r in poor.iterrows():
        print(f"  [{r['verdict']}] {r['palette']} under {r['vision']}: {r['closest_pair']} (dE {r['min_delta_e']})")
    print("\nWCAG contrast of status colours used as text:")
    print(audit[audit["check"] == "WCAG text contrast"][["palette", "vision", "min_delta_e", "verdict"]]
          .rename(columns={"vision": "text", "min_delta_e": "ratio"}).to_string(index=False))

    # --- figure ---
    fig, axes = plt.subplots(len(PALETTES), len(VISIONS), figsize=(16, 1.75 * len(PALETTES)))
    for i, (name, pal) in enumerate(PALETTES.items()):
        for j, vision in enumerate(VISIONS):
            ax = axes[i, j]
            for k, hx in enumerate(pal.values()):
                ax.add_patch(Rectangle((k, 0), 1, 1, color=simulate(hex_to_rgb(hx), vision)))
            de, _, _ = min_pair(pal, vision)
            ax.set_xlim(0, len(pal))
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.set_title(f"{name} | {vision}\nmin dE {de:.0f} ({verdict(de)})", fontsize=8.5,
                         color="#B22222" if verdict(de) == "POOR" else "black")
    fig.suptitle("Colour-Blind Accessibility Audit (simulated colour vision deficiency)",
                 fontsize=13, fontweight="bold")
    save_fig(fig, "stage5_colour_accessibility")
    return audit


# ======================================================================
# PART B3: Dashboard audit checklist
# ======================================================================
def part_b_checklist(counts: pd.DataFrame, lie: float, audit: pd.DataFrame) -> pd.DataFrame:
    dash = audit[(audit["check"] == "CVD distinguishability") & (audit["palette"] == "Dashboard status")]
    naive = audit[(audit["check"] == "CVD distinguishability") & (audit["palette"] == "Naive traffic light")]
    worst = dash.loc[dash["min_delta_e"].idxmin()]
    rows = [
        ("Bar charts start at zero", "PASS",
         "Incident, equipment-hours and task-delay bars use a zero baseline."),
        ("Truncated-axis risk", "DEMONSTRATED",
         f"A truncated axis would exaggerate the contractor overrun gap {lie:.1f}x; dashboard avoids it."),
        ("Dual-axis charts", "RISK",
         "Hazard vs rainfall uses two y-axes. Mitigation: rain bars hang from the top in a different colour, both axes titled."),
        ("Colour only encoding", "PASS",
         "Alert cards always print the status word (SAFE / WATCH / ALERT / OVER BUDGET) next to the colour."),
        ("Colour-blind safe palette", "MARGINAL (mitigated)",
         f"Worst case: {worst['vision']}, {worst['closest_pair']} (dE {worst['min_delta_e']:.0f}, target 20). "
         f"The naive red/amber/green palette scores dE {naive['min_delta_e'].min():.0f} on this metric, so the "
         "dashboard palette is not better by distance alone. Every card also prints its status word, "
         "so colour is never the only cue."),
        ("Incident data completeness", "FINDING",
         f"{int(counts['unreported'].sum())} of {int(counts['total'].sum())} incidents were never reported. "
         "Near-misses are the least reported; major and critical are reported almost always. Differences between "
         "contractors are not statistically significant, so a register-only chart understates risk overall, "
         "not for one named contractor."),
        ("Privacy of workers", "PASS",
         "Worker positions are shown as anonymous dots by contractor, never by name or ID."),
    ]
    out = pd.DataFrame(rows, columns=["check", "result", "evidence_or_action"])
    print("\nDashboard audit checklist:")
    print(out.to_string(index=False))
    return out


# ======================================================================
# PART C1: Correlation tests and ANOVA on cost
# ======================================================================
def part_c_tests(master: pd.DataFrame, budget: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("PART C: STATISTICAL ANALYTICS")
    print("=" * 60)
    print("\nCorrelation tests (daily data, n = %d):" % len(master))
    pairs = [("rain_mm", "avg_hazard_index"), ("rain_mm", "variance_pct"),
             ("avg_hazard_index", "incidents"), ("worker_hours", "incidents")]
    for x, y in pairs:
        d = master[[x, y]].dropna()
        r, p = stats.pearsonr(d[x], d[y])
        add_test(f"Pearson: {x} vs {y}", r, p, f"r={r:+.2f}")
        rho, p2 = stats.spearmanr(d[x], d[y])
        add_test(f"Spearman: {x} vs {y}", rho, p2, f"rho={rho:+.2f}")

    print("\nOne-way ANOVA: daily cost variance (%) across contractors:")
    daily = (budget.groupby(["date", "contractor"])[["planned_cost_bdt", "actual_cost_bdt"]]
             .sum().reset_index())
    daily["variance_pct"] = (daily["actual_cost_bdt"] / daily["planned_cost_bdt"] - 1) * 100
    groups = [g["variance_pct"].to_numpy() for _, g in daily.groupby("contractor")]
    f, p = stats.f_oneway(*groups)
    add_test("ANOVA: daily cost variance across contractors", f, p)
    tukey = pairwise_tukeyhsd(daily["variance_pct"], daily["contractor"], alpha=0.05)
    print("\nTukey HSD post-hoc (which contractor pairs differ):")
    print(tukey.summary())
    return daily


# ======================================================================
# PART C2: Multi-variable regression of task delay
# ======================================================================
def part_c_regression(tasks: pd.DataFrame):
    df = tasks[["delay_days"] + PREDICTORS].dropna().copy()
    formula = "delay_days ~ " + " + ".join(PREDICTORS)
    model = smf.ols(formula, data=df).fit()

    z = (df - df.mean()) / df.std()
    zmodel = smf.ols(formula, data=z).fit()

    X = sm.add_constant(df[PREDICTORS])
    vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])],
                    index=PREDICTORS)
    bp_p = het_breuschpagan(model.resid, model.model.exog)[1]
    sw_p = stats.shapiro(model.resid).pvalue

    ci, zci = model.conf_int(), zmodel.conf_int()
    coef = pd.DataFrame({"coef": model.params, "std_err": model.bse, "t": model.tvalues,
                         "p_value": model.pvalues, "ci_low": ci[0], "ci_high": ci[1],
                         "std_beta": zmodel.params, "std_beta_ci_low": zci[0],
                         "std_beta_ci_high": zci[1]})
    coef["VIF"] = vif

    print("\nMulti-variable OLS regression: milestone-task delay (days), n = %d" % len(df))
    print(f"  R2 = {model.rsquared:.3f} | adj R2 = {model.rsquared_adj:.3f} | "
          f"F = {model.fvalue:.1f} (p = {fmt_p(model.f_pvalue)}) | RMSE = {np.sqrt(model.mse_resid):.2f} days")
    print(coef.round(4).to_string())
    print(f"  Breusch-Pagan (heteroscedasticity) p = {bp_p:.3f} | Shapiro-Wilk (residual normality) p = {sw_p:.3f}")
    print(f"  Max VIF = {vif.max():.2f} (below 5 means multicollinearity is not a concern)")

    add_test("Regression overall F-test (task delay)", model.fvalue, model.f_pvalue,
             f"R2={model.rsquared:.2f}")
    add_test("Breusch-Pagan test of constant variance", het_breuschpagan(model.resid, model.model.exog)[0], bp_p)
    add_test("Shapiro-Wilk test of residual normality", stats.shapiro(model.resid).statistic, sw_p)

    (cfg.REPORT_DIR / "stage5_regression_summary.txt").write_text(
        model.summary().as_text() + "\n\nStandardized coefficients (z-scored variables):\n"
        + coef[["std_beta", "std_beta_ci_low", "std_beta_ci_high", "VIF"]].round(4).to_string(),
        encoding="utf-8")

    # ---------- diagnostics figure ----------
    fitted, resid = model.fittedvalues, model.resid
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    ax = axes[0, 0]
    order = list(PREDICTORS)[::-1]
    beta = zmodel.params[order]
    lo, hi = zci.loc[order, 0], zci.loc[order, 1]
    sig = zmodel.pvalues[order] < 0.05
    ax.errorbar(beta, range(len(order)), xerr=[beta - lo, hi - beta], fmt="none",
                ecolor="#555555", capsize=4)
    ax.scatter(beta, range(len(order)), s=70, color=[RED if s else "#999999" for s in sig], zorder=3)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([PRED_LABELS[o] for o in order])
    ax.set_xlabel("Standardized coefficient (95% CI)")
    ax.set_title("Which factors drive delay? (red = significant)")

    ax = axes[0, 1]
    ax.scatter(fitted, df["delay_days"], color="#0072B2", alpha=0.7, edgecolor="white")
    lim = [min(fitted.min(), df["delay_days"].min()) - 1, max(fitted.max(), df["delay_days"].max()) + 1]
    ax.plot(lim, lim, color="black", linestyle="--", label="Perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Predicted delay (days)")
    ax.set_ylabel("Actual delay (days)")
    ax.set_title(f"Actual vs Predicted (R2 = {model.rsquared:.2f})")
    ax.legend()

    ax = axes[1, 0]
    ax.scatter(fitted, resid, color="#009E73", alpha=0.7, edgecolor="white")
    ax.axhline(0, color="black", linestyle="--")
    ax.set_xlabel("Fitted value")
    ax.set_ylabel("Residual (days)")
    ax.set_title(f"Residuals vs Fitted (Breusch-Pagan p = {bp_p:.2f})")

    sm.qqplot(resid, line="45", fit=True, ax=axes[1, 1], markerfacecolor="#CC79A7",
              markeredgecolor="white")
    axes[1, 1].set_title(f"Residual Q-Q Plot (Shapiro-Wilk p = {sw_p:.2f})")
    fig.suptitle("Multi-variable Regression: Milestone Task Delay", fontsize=14, fontweight="bold")
    save_fig(fig, "stage5_regression_diagnostics")

    # ---------- regression overlay figure ----------
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, col in zip(axes.ravel(), PREDICTORS):
        sns.regplot(data=df, x=col, y="delay_days", ax=ax, ci=95,
                    scatter_kws={"alpha": 0.65, "color": "#0072B2", "edgecolor": "white"},
                    line_kws={"color": RED, "linewidth": 2.5})
        r, p = stats.pearsonr(df[col], df["delay_days"])
        ax.set_title(f"{PRED_LABELS[col]}\nr = {r:+.2f}, p = {fmt_p(p)}")
        ax.set_xlabel(PRED_LABELS[col])
        ax.set_ylabel("Task delay (days)")
    last = axes.ravel()[-1]
    last.axis("off")
    last.text(0.02, 0.5,
              f"Model summary\n\nR2 = {model.rsquared:.2f}\nAdj R2 = {model.rsquared_adj:.2f}\n"
              f"RMSE = {np.sqrt(model.mse_resid):.1f} days\nn = {len(df)} tasks\n\n"
              "Red lines: simple regression\nwith 95% confidence band",
              fontsize=12, va="center")
    fig.suptitle("Regression Overlays: Delay vs Each Predictor", fontsize=14, fontweight="bold")
    save_fig(fig, "stage5_regression_overlays")
    return model, coef


# ======================================================================
# Key findings (useful for the report and the viva)
# ======================================================================
def print_findings(counts, over, lie, audit, model, coef) -> None:
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)
    real = counts["total"].sort_values()
    seen = counts["reported"].sort_values()
    print(f"  Fewest REPORTED incidents : {seen.index[0]} ({int(seen.iloc[0])})  <- looks safest in the register")
    print(f"  Fewest ACTUAL incidents   : {real.index[0]} ({int(real.iloc[0])})")
    worst = counts["rate_pct"].idxmin()
    print(f"  Lowest reporting rate     : {worst} ({counts.loc[worst, 'rate_pct']:.0f}% of its incidents reported)")
    print(f"  Truncated axis exaggerates the overrun gap by {lie:.1f}x")
    cvd = audit[audit["check"] == "CVD distinguishability"]
    for name in ("Naive traffic light", "Dashboard status"):
        sub = cvd[cvd["palette"] == name]
        w = sub.loc[sub["min_delta_e"].idxmin()]
        print(f"  {name:<20}: worst case {w['vision']} dE {w['min_delta_e']:.0f} ({w['closest_pair']}, {w['verdict']})")
    sig = coef.drop("Intercept")
    sig = sig[sig["p_value"] < 0.05].sort_values("std_beta", key=abs, ascending=False)
    print(f"  Delay model R2 {model.rsquared:.2f}; significant drivers (strongest first): "
          f"{', '.join(PRED_LABELS[i] for i in sig.index) or 'none'}")


# ======================================================================
# Main
# ======================================================================
def main() -> None:
    cfg.ensure_dirs()
    print("=" * 60)
    print("STAGE 5: ETHICS, BIAS AUDIT & STATISTICAL ANALYTICS")
    print("=" * 60)
    incidents, tasks, budget, master = load_data()

    counts = part_a_reporting(incidents)
    over, visual_ratio, data_ratio, lie = part_b_misleading_axis(budget)
    audit = part_b_colour_audit()
    checklist = part_b_checklist(counts, lie, audit)
    part_c_tests(master, budget)
    model, coef = part_c_regression(tasks)

    pd.DataFrame(TESTS).to_csv(cfg.PROCESSED_DIR / "stage5_statistical_tests.csv", index=False)
    coef.round(5).to_csv(cfg.PROCESSED_DIR / "stage5_regression_coefficients.csv")
    audit.to_csv(cfg.PROCESSED_DIR / "stage5_colour_audit.csv", index=False)
    checklist.to_csv(cfg.PROCESSED_DIR / "stage5_visual_audit_checklist.csv", index=False)

    print_findings(counts, over, lie, audit, model, coef)
    print("\nStage 5 complete. Figures in figures/, tables in data/processed/, "
          "regression summary in report/")


if __name__ == "__main__":
    main()