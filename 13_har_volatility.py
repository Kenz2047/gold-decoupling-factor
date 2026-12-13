# %% [markdown]
# # 13 - HAR volatility forecasting, done properly
#
# The ablation in script 12 showed the alternative data SUBTRACTING value. Before
# concluding it is worthless, the specification deserves a fair test, because the
# one used was wrong in two ways the literature is explicit about.
#
# ## What was wrong
#
#   1. **No HAR benchmark.** Corsi (2009)'s Heterogeneous AutoRegressive model is
#      the standard for realised volatility: today's volatility is explained by
#      its own daily, weekly and monthly averages, reflecting traders operating at
#      different horizons. The earlier "baseline" used three arbitrary lags, which
#      is a crude imitation.
#   2. **Random Forest on 19 features and 907 weeks.** HAR is linear and works
#      precisely because it is parsimonious. Throwing a flexible learner at a
#      small sample is how the alternative data ended up adding noise.
#
# The literature's own finding is that attention and sentiment measures add power
# **beyond HAR-family models**, though modestly. So the honest test is HAR versus
# HAR plus news - not Random Forest versus Random Forest.
#
# ## Two further corrections
#
#   * Realised variance is computed from DAILY returns within each week, which is
#     the proper estimator, rather than a rolling standard deviation of weekly
#     returns.
#   * The model is estimated on LOG realised variance. RV is strongly
#     right-skewed; logs are standard in this literature and make OLS appropriate.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_sources import fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
MIN_TRAIN = 200
WEEKS = 52.0

# %%
# --- Realised variance from daily returns ---------------------------------------

daily = fetch_lbma_gold_pm()
daily_ret = np.log(daily).diff().dropna()

# Weekly realised variance = sum of squared daily returns in the week. This is the
# standard estimator and is far less noisy than a standard deviation of weekly
# returns, which throws away all the within-week information.
rv = (daily_ret ** 2).resample("W-FRI").sum()
rv = rv[rv > 0]
log_rv = np.log(rv)

# HAR components: this week, the past month (4 weeks), the past quarter (13).
har = pd.DataFrame({
    "rv_w": log_rv,
    "rv_m": log_rv.rolling(4).mean(),
    "rv_q": log_rv.rolling(13).mean(),
    "y": log_rv.shift(-1),          # next week's log realised variance
})

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
gdf = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)

har["news_volume"] = np.log(signals["news_volume"].reindex(har.index).clip(lower=1))
har["news_sentiment"] = signals["news_sentiment"].reindex(har.index)
har["gpr"] = np.log(signals["gpr"].reindex(har.index).clip(lower=1))
har["gdf"] = gdf["gdf_ew"].reindex(har.index)

data = har.dropna()
print(f"Sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} weeks)")

HAR_BASE = ["rv_w", "rv_m", "rv_q"]
SPECS = {
    "HAR (Corsi 2009)": HAR_BASE,
    "HAR + news volume": HAR_BASE + ["news_volume"],
    "HAR + GPR": HAR_BASE + ["gpr"],
    "HAR + GDF": HAR_BASE + ["gdf"],
    "HAR + news + sentiment": HAR_BASE + ["news_volume", "news_sentiment"],
    "HAR + all news/alt": HAR_BASE + ["news_volume", "news_sentiment", "gpr", "gdf"],
}

# %%
# --- In-sample: are the added terms significant at all? --------------------------
# A quick check before spending effort out-of-sample. Reported with HAC standard
# errors because volatility errors are autocorrelated.

print("\n=== IN-SAMPLE COEFFICIENTS (HAC standard errors) ===")
for label, cols in SPECS.items():
    model = sm.OLS(data["y"], sm.add_constant(data[cols])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4})
    extras = [c for c in cols if c not in HAR_BASE]
    detail = "  ".join(f"{c}={model.params[c]:+.3f}(p={model.pvalues[c]:.3f})" for c in extras)
    print(f"  {label:26s} R2={model.rsquared:.3f}  {detail}")

# %%
# --- Walk-forward, out-of-sample ---------------------------------------------------


def walk_forward_ols(cols: list[str]) -> pd.Series:
    """Expanding-window OLS. Refit every week is cheap for a linear model and
    removes any question of stale parameters."""
    preds, dates = [], []
    for i in range(MIN_TRAIN, len(data)):
        train = data.iloc[:i]
        model = sm.OLS(train["y"], sm.add_constant(train[cols])).fit()
        row = sm.add_constant(data[cols], has_constant="add").iloc[[i]]
        preds.append(float(model.predict(row)[0]))
        dates.append(data.index[i])
    return pd.Series(preds, index=pd.DatetimeIndex(dates, name="date"))


def oos_r2(truth: pd.Series, pred: pd.Series, naive: pd.Series) -> float:
    return 1.0 - ((truth - pred) ** 2).sum() / ((truth - naive) ** 2).sum()


print("\nRunning walk-forward...")
forecasts = {label: walk_forward_ols(cols) for label, cols in SPECS.items()}

# Two benchmarks: the expanding mean (unconditional) and a random walk (last
# week's RV), which is the harder and more honest one for volatility.
naive_mean = data["y"].expanding().mean().shift(1)
naive_rw = data["rv_w"]

rows = []
for label, pred in forecasts.items():
    aligned = pd.DataFrame({"y": data["y"], "p": pred,
                            "nm": naive_mean, "nr": naive_rw}).dropna()
    for period, sub in [("full", aligned),
                        ("pre-2022", aligned.loc[aligned.index < BREAK_DATE]),
                        ("post-2022", aligned.loc[aligned.index >= BREAK_DATE])]:
        if len(sub) < 30:
            continue
        rows.append({
            "spec": label, "period": period, "n": len(sub),
            "r2_vs_mean": oos_r2(sub["y"], sub["p"], sub["nm"]),
            "r2_vs_randomwalk": oos_r2(sub["y"], sub["p"], sub["nr"]),
        })

results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "har_volatility_results.csv", index=False)

print("\n=== OUT-OF-SAMPLE R2 ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = results[results["period"] == period]
    if block.empty:
        continue
    print(f"\n--- {period} (n={block['n'].iloc[0]}) ---")
    print(block[["spec", "r2_vs_mean", "r2_vs_randomwalk"]].round(4).to_string(index=False))

# %%
# --- The comparison that decides it -------------------------------------------------

print("\n=== DOES THE ALTERNATIVE DATA BEAT PLAIN HAR? ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = results[results["period"] == period].set_index("spec")["r2_vs_mean"]
    if "HAR (Corsi 2009)" not in block:
        continue
    base = block["HAR (Corsi 2009)"]
    print(f"\n{period}: HAR alone = {base:+.4f}")
    for label in block.index:
        if label == "HAR (Corsi 2009)":
            continue
        print(f"   {label:26s} {block[label]:+.4f}   ({block[label] - base:+.4f})")

print(f"\nSaved: {RESULTS_DIR / 'har_volatility_results.csv'}")
