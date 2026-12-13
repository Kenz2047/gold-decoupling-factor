# %% [markdown]
# # 14 - Predicting volatility SPIKES rather than the level
#
# Three tests have now found the alternative data adding nothing: to returns, to
# a trading strategy, and to a proper HAR volatility forecast. This is the last
# well-founded idea, and it rests on a specific weakness of HAR.
#
# ## The argument
#
# HAR works by persistence: volatility is high today because it was high
# recently. That makes it excellent at tracking gradual changes and
# **structurally poor at jumps**, because a jump has no past to extrapolate
# from.
#
# News is the natural candidate to fill exactly that gap. A major event does not
# make markets gradually more agitated - it breaks the level. So if attention
# data is useful anywhere, it should be in predicting the ARRIVAL of turbulence,
# not its persistence.
#
# ## Design
#
#   * **Target**: binary - is next week's realised variance in the top 20% of its
#     trailing distribution? This is classification, not regression, and the
#     right metric is AUC (0.5 = coin flip).
#   * **Predictors**: HAR components as the benchmark, then news added as both
#     LEVELS and CHANGES. The change matters: a surge in coverage is a shock,
#     whereas a high level is just a persistently newsworthy period, which HAR
#     already captures.
#   * Walk-forward throughout, as elsewhere.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from data_sources import fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
MIN_TRAIN = 250
SPIKE_QUANTILE = 0.80        # top 20% of weeks
TRAILING_WINDOW = 104        # 2 years, for the point-in-time spike threshold

# %%
# --- Data ---------------------------------------------------------------------------

daily_ret = np.log(fetch_lbma_gold_pm()).diff().dropna()
rv = (daily_ret ** 2).resample("W-FRI").sum()
rv = rv[rv > 0]
log_rv = np.log(rv)

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
gdf = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)

frame = pd.DataFrame({
    "rv_w": log_rv,
    "rv_m": log_rv.rolling(4).mean(),
    "rv_q": log_rv.rolling(13).mean(),
})

news_vol = np.log(signals["news_volume"].reindex(frame.index).clip(lower=1))
gpr = np.log(signals["gpr"].reindex(frame.index).clip(lower=1))

# Levels AND changes. A SURGE in attention is the shock; a high level is simply a
# newsworthy stretch, which the HAR terms already describe.
frame["news_level"] = news_vol
frame["news_chg1"] = news_vol.diff()
frame["news_chg4"] = news_vol - news_vol.rolling(4).mean()
frame["gpr_level"] = gpr
frame["gpr_chg1"] = gpr.diff()
frame["gpr_chg4"] = gpr - gpr.rolling(4).mean()
frame["sentiment"] = signals["news_sentiment"].reindex(frame.index)
frame["gdf"] = gdf["gdf_ew"].reindex(frame.index)

# The spike threshold is TRAILING, so it uses only information available at the
# time. A full-sample quantile would leak the future into the label.
threshold = log_rv.rolling(TRAILING_WINDOW).quantile(SPIKE_QUANTILE)
frame["y"] = (log_rv.shift(-1) > threshold).astype(int)

data = frame.dropna()
print(f"Sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} weeks)")
print(f"Spike frequency: {data['y'].mean():.1%} of weeks")

HAR_BASE = ["rv_w", "rv_m", "rv_q"]
SPECS = {
    "HAR only": HAR_BASE,
    "HAR + news level": HAR_BASE + ["news_level"],
    "HAR + news CHANGE": HAR_BASE + ["news_chg1", "news_chg4"],
    "HAR + GPR change": HAR_BASE + ["gpr_chg1", "gpr_chg4"],
    "HAR + GDF": HAR_BASE + ["gdf"],
    "HAR + all shocks": HAR_BASE + ["news_chg1", "news_chg4", "gpr_chg1", "gpr_chg4", "sentiment"],
}

# %%
# --- Walk-forward classification ------------------------------------------------------


def walk_forward_auc(cols: list[str]) -> pd.Series:
    """Expanding-window logistic regression, refit every 13 weeks."""
    probs, dates, model = [], [], None
    for i in range(MIN_TRAIN, len(data)):
        if (i - MIN_TRAIN) % 13 == 0 or model is None:
            train = data.iloc[:i]
            if train["y"].nunique() < 2:
                continue
            model = LogisticRegression(max_iter=1000, C=1.0)
            # Standardise on TRAINING statistics only.
            mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)
            model.fit(((train[cols] - mu) / sd).values, train["y"].values)
            model._mu, model._sd = mu, sd
        row = (data[cols].iloc[[i]] - model._mu) / model._sd
        probs.append(float(model.predict_proba(row.values)[0, 1]))
        dates.append(data.index[i])
    return pd.Series(probs, index=pd.DatetimeIndex(dates, name="date"))


print("\nRunning walk-forward classification...")
rows = []
for label, cols in SPECS.items():
    pred = walk_forward_auc(cols)
    aligned = pd.DataFrame({"y": data["y"], "p": pred}).dropna()
    for period, sub in [("full", aligned),
                        ("pre-2022", aligned.loc[aligned.index < BREAK_DATE]),
                        ("post-2022", aligned.loc[aligned.index >= BREAK_DATE])]:
        if len(sub) < 40 or sub["y"].nunique() < 2:
            continue
        rows.append({
            "spec": label, "period": period, "n": len(sub),
            "spike_rate": float(sub["y"].mean()),
            "auc": float(roc_auc_score(sub["y"], sub["p"])),
        })
    print(f"  {label} done")

results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "volatility_spike_results.csv", index=False)

print("\n=== AUC: CAN VOLATILITY SPIKES BE PREDICTED? ===")
print("(0.50 = coin flip, 0.60 = useful, 0.70 = strong)\n")
for period in ["full", "pre-2022", "post-2022"]:
    block = results[results["period"] == period]
    if block.empty:
        continue
    print(f"--- {period} (n={block['n'].iloc[0]}, spikes={block['spike_rate'].iloc[0]:.1%}) ---")
    print(block[["spec", "auc"]].round(4).to_string(index=False))
    print()

print("=== DOES NEWS ADD ANYTHING OVER HAR? ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = results[results["period"] == period].set_index("spec")["auc"]
    if "HAR only" not in block:
        continue
    base = block["HAR only"]
    print(f"\n{period}: HAR alone AUC = {base:.4f}")
    for label in block.index:
        if label != "HAR only":
            print(f"   {label:22s} {block[label]:.4f}   ({block[label] - base:+.4f})")

print(f"\nSaved: {RESULTS_DIR / 'volatility_spike_results.csv'}")
