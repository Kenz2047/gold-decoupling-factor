# %% [markdown]
# # 02b - Structural Break: Rigorous Tests
#
# The headline result in 02 (levels R^2 falling from ~0.82 to ~0.12) is a
# *levels* regression between two trending, non-stationary series. Granger &
# Newbold (1974) showed such regressions produce high R^2 and significant
# t-statistics even when no relationship exists ("spurious regression"), so the
# raw R^2 drop is not by itself defensible evidence.
#
# This script replaces that weak claim with three stronger ones:
#
#   1. **Unit-root tests (ADF)** - establish whether the series are actually
#      non-stationary in levels and stationary in first differences. This is
#      what justifies (or rules out) a levels regression in the first place.
#   2. **Engle-Granger cointegration** - tests whether a genuine *long-run
#      equilibrium* linked gold to real yields pre-2022, and whether that link
#      disappears post-2022. This is the rigorous statement of "decoupling":
#      not "R^2 fell" but "the long-run anchor broke".
#   3. **Endogenous break date (sup-Wald / Quandt-Andrews)** - instead of
#      assuming Feb-2022, scan every candidate break date and let the data pick
#      the most likely one. If the data independently selects 2022, the
#      evidence is far more convincing than imposing the date a priori.
#
# Plus a rolling-window R^2 / correlation, which shows the degradation over
# time and avoids comparing a 277-observation sample to a 53-observation one.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint

# %%
# --- Configuration -----------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
ROLLING_WINDOW = 36   # months (3 years) for the rolling regression
TRIM = 0.15           # trim 15% at each end when scanning for an endogenous break

# Uses the AUDITED dataset written by 02c: official LBMA Gold Price PM (the
# physical market benchmark, administered by ICE), month-end aligned on both
# sides. The earlier input mixed a MONTHLY-AVERAGE gold price with a MONTH-END
# real yield, which attenuated every return-based statistic - see 02c.
# Run 02c first if this file is missing.
data = pd.read_csv(CLEAN_DIR / "erb_harvey_monthly_A_month_END.csv",
                   index_col="date", parse_dates=True)[["log_real_gold", "real_yield_10y"]].dropna()

print(f"Sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} monthly obs)")

# %%
# --- 1. Unit-root tests (ADF) --------------------------------------------------
# H0 of ADF: the series HAS a unit root (is non-stationary).
# p > 0.05 -> cannot reject -> treat as non-stationary (I(1)).
# p < 0.05 -> reject -> stationary (I(0)).


def adf_row(series: pd.Series, label: str) -> dict:
    stat, pval, _, nobs, crit, _ = adfuller(series.dropna(), autolag="AIC")
    return {
        "series": label,
        "adf_stat": stat,
        "p_value": pval,
        "n": nobs,
        "crit_5pct": crit["5%"],
        "conclusion": "non-stationary (I(1))" if pval > 0.05 else "stationary (I(0))",
    }


adf_results = pd.DataFrame([
    adf_row(data["log_real_gold"], "log real gold price (levels)"),
    adf_row(data["real_yield_10y"], "10Y real yield (levels)"),
    adf_row(data["log_real_gold"].diff(), "log real gold price (1st diff)"),
    adf_row(data["real_yield_10y"].diff(), "10Y real yield (1st diff)"),
])

print("\n=== 1. ADF unit-root tests ===")
print(adf_results.to_string(index=False))
adf_results.to_csv(RESULTS_DIR / "break_adf_tests.csv", index=False)

# %%
# --- 2. Engle-Granger cointegration --------------------------------------------
# H0 of the EG test: NO cointegration (the residuals of the levels regression
# have a unit root, i.e. the two series drift apart -> the regression is
# spurious). p < 0.05 -> reject -> a genuine long-run equilibrium exists.


def coint_row(df: pd.DataFrame, label: str) -> dict:
    y, x = df["log_real_gold"], df["real_yield_10y"]
    stat, pval, crit = coint(y, x)
    return {
        "period": label,
        "n": len(df),
        "eg_stat": stat,
        "p_value": pval,
        "crit_5pct": crit[1],
        "conclusion": "COINTEGRATED (real link)" if pval < 0.05 else "NOT cointegrated (spurious)",
    }


pre = data.loc[data.index < BREAK_DATE]
post = data.loc[data.index >= BREAK_DATE]

coint_results = pd.DataFrame([
    coint_row(data, "full sample"),
    coint_row(pre, "pre-Feb2022"),
    coint_row(post, "post-Feb2022"),
])

print("\n=== 2. Engle-Granger cointegration tests ===")
print(coint_results.to_string(index=False))
print("\nNOTE: the post-2022 sub-sample is short (n=%d); cointegration tests have low"
      " power in short samples, so a non-rejection there is suggestive, not conclusive."
      % len(post))
coint_results.to_csv(RESULTS_DIR / "break_cointegration_tests.csv", index=False)

# %%
# --- 3. Endogenous break date (sup-Wald / Quandt-Andrews) ----------------------
# Rather than imposing Feb-2022, compute the Chow F-statistic at every candidate
# break date in the trimmed middle of the sample, and take the maximum. The
# argmax is the break date the DATA selects on its own.


def chow_f(df: pd.DataFrame, break_idx: int) -> float:
    """Chow F-statistic for a break at position break_idx."""
    y, X = df["log_real_gold"], sm.add_constant(df[["real_yield_10y"]])
    pooled = sm.OLS(y, X).fit()
    d1, d2 = df.iloc[:break_idx], df.iloc[break_idx:]
    m1 = sm.OLS(d1["log_real_gold"], sm.add_constant(d1[["real_yield_10y"]])).fit()
    m2 = sm.OLS(d2["log_real_gold"], sm.add_constant(d2[["real_yield_10y"]])).fit()
    k = X.shape[1]
    rss_split = m1.ssr + m2.ssr
    df2 = len(df) - 2 * k
    return ((pooled.ssr - rss_split) / k) / (rss_split / df2)


lo, hi = int(len(data) * TRIM), int(len(data) * (1 - TRIM))
scan = [(data.index[i], chow_f(data, i)) for i in range(lo, hi)]
scan_df = pd.DataFrame(scan, columns=["candidate_date", "chow_f"])
best = scan_df.loc[scan_df["chow_f"].idxmax()]

print("\n=== 3. Endogenous break date (sup-Wald scan) ===")
print(f"Data-selected break date: {best['candidate_date'].date()}  (max Chow F = {best['chow_f']:.1f})")
print(f"Imposed break date       : {pd.Timestamp(BREAK_DATE).date()}")
print("\nTop 5 candidate break dates by Chow F:")
print(scan_df.nlargest(5, "chow_f").to_string(index=False))
print("\nNOTE: the sup-Wald statistic does not follow a standard F distribution "
      "(the break date is estimated, not given), so Andrews (1993) critical values "
      "apply. We report the SELECTED DATE as the evidence, not a p-value.")
scan_df.to_csv(RESULTS_DIR / "break_endogenous_scan.csv", index=False)

# %%
# --- 4. Rolling-window R^2 and correlation -------------------------------------
# Avoids comparing a 277-obs sample to a 53-obs one: instead shows how the
# relationship degrades continuously through time.

roll_r2, roll_corr = [], []
for end in range(ROLLING_WINDOW, len(data) + 1):
    window = data.iloc[end - ROLLING_WINDOW:end]
    model = sm.OLS(window["log_real_gold"], sm.add_constant(window[["real_yield_10y"]])).fit()
    roll_r2.append((window.index[-1], model.rsquared))
    d = window.diff().dropna()
    roll_corr.append((window.index[-1], d["log_real_gold"].corr(d["real_yield_10y"])))

roll = pd.DataFrame(roll_r2, columns=["date", "rolling_r2"]).set_index("date")
roll["rolling_corr_diff"] = pd.DataFrame(roll_corr, columns=["date", "c"]).set_index("date")["c"]
roll.to_csv(RESULTS_DIR / "break_rolling_r2.csv")

print(f"\n=== 4. Rolling {ROLLING_WINDOW}-month window ===")
print(f"Mean rolling R^2 pre-2022 : {roll.loc[roll.index < BREAK_DATE, 'rolling_r2'].mean():.3f}")
print(f"Mean rolling R^2 post-2022: {roll.loc[roll.index >= BREAK_DATE, 'rolling_r2'].mean():.3f}")
print(f"Mean rolling corr (diffs) pre-2022 : {roll.loc[roll.index < BREAK_DATE, 'rolling_corr_diff'].mean():.3f}")
print(f"Mean rolling corr (diffs) post-2022: {roll.loc[roll.index >= BREAK_DATE, 'rolling_corr_diff'].mean():.3f}")

# %%
# --- 5. Figure: rolling R^2 and rolling correlation ----------------------------

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

axes[0].plot(roll.index, roll["rolling_r2"], color="steelblue")
axes[0].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1, label="Feb-2022")
axes[0].axvline(best["candidate_date"], color="crimson", linestyle=":", linewidth=1.5,
                label=f"Data-selected break ({best['candidate_date'].date()})")
axes[0].set_ylabel(f"Rolling {ROLLING_WINDOW}m R² (levels)")
axes[0].set_title("Erb-Harvey relationship through time: levels R² and return correlation")
axes[0].legend(loc="lower left", fontsize=9)

axes[1].plot(roll.index, roll["rolling_corr_diff"], color="darkgoldenrod")
axes[1].axhline(0, color="grey", linewidth=0.8)
axes[1].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
axes[1].set_ylabel(f"Rolling {ROLLING_WINDOW}m corr (1st differences)")
axes[1].set_xlabel("Date")

fig.tight_layout()
fig.savefig(RESULTS_DIR / "break_rolling_analysis.png", dpi=150)
print(f"\nSaved figure to {RESULTS_DIR / 'break_rolling_analysis.png'}")

# %%
# --- 6. Benchmark the slope against published estimates ------------------------
# Chicago Fed (2021) reports ~-3.4% real gold price per +1pp of 10Y real yield.
# Our slope is in log points per percentage point, so it is directly comparable.

for label, df in [("pre-Feb2022", pre), ("post-Feb2022", post), ("full sample", data)]:
    m = sm.OLS(df["log_real_gold"], sm.add_constant(df[["real_yield_10y"]])).fit()
    slope = m.params["real_yield_10y"]
    print(f"{label:14s}: {slope * 100:+.1f}% real gold price per +1pp real yield "
          f"(t={m.tvalues['real_yield_10y']:.1f})")
print("Published benchmark (Chicago Fed, 2021): approximately -3.4% per +1pp")
