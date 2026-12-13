# %% [markdown]
# # 19 - The last strategy worth testing: gold RELATIVE to silver
#
# Every trading test in this project asked gold-specific signals to forecast gold
# outright. Script 18 showed why that could never work: gold's post-2022 move is
# shared with silver almost exactly (the gold-minus-silver spread decouples by
# -7.9%/yr, t=-0.82, p=0.41), so most of what these signals were asked to predict
# is variation they cannot possibly contain.
#
# Central banks do not buy silver. Neither COFER, nor TIC, nor Swiss refinery flows
# to Asia describe anything silver does. If those series carry information, it is
# information about gold **relative to silver** - which is precisely the component
# they measure and the one this script targets.
#
# This is still a gold strategy. Long gold against short silver isolates gold's own
# drivers rather than abandoning them; it is the cleanest available expression of
# the project's thesis.
#
# ## Why the odds are better here
#
#   * The spread's volatility is far below gold's, so a given amount of signal
#     translates into a much higher information ratio.
#   * The shared macro and monetary noise that swamped every earlier test cancels
#     across the two legs.
#   * A spread is self-financing, so its Sharpe is not bounded by gold's beta -
#     which is what capped every long-only variant at buy-and-hold.
#
# ## Discipline, given three false positives already killed today
#
#   * **Publication dating**, not economic-period dating. This is a forecast, so
#     the un-lagged signals used for attribution in scripts 17 and 18 would be
#     look-ahead here.
#   * Positions **lagged one period** and charged costs on **both legs**.
#   * Walk-forward throughout; no parameter chosen by looking at the result.
#   * Reported against the honest benchmarks: gold buy-and-hold, and the spread
#     held passively with no signal at all.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf

from data_sources import fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2022-02-28")
MIN_TRAIN = 60          # months before the first forecast
COST_BPS = 10.0         # two legs, so double the single-asset assumption
MONTHS = 12.0

# %%
# --- The spread ---------------------------------------------------------------------

gold_m = np.log(fetch_lbma_gold_pm().resample("ME").last()).diff()
slv = yf.download("SLV", start="2005-01-01", progress=False, auto_adjust=True)
if isinstance(slv.columns, pd.MultiIndex):
    slv.columns = slv.columns.get_level_values(0)
silver_m = np.log(slv["Close"].resample("ME").last()).diff()

spread = (gold_m - silver_m).dropna().rename("spread")
print(f"Gold-minus-silver spread: {spread.index.min().date()} -> {spread.index.max().date()}")
print(f"  spread volatility {spread.std()*np.sqrt(MONTHS):.2%} vs gold {gold_m.std()*np.sqrt(MONTHS):.2%}")

# %%
# --- Gold-specific signals, PUBLICATION dated ------------------------------------------
# The weekly file is already release-activated, so resampling preserves
# point-in-time validity. Nothing here undoes the lag - that transformation was
# legitimate for attribution and would be look-ahead for a forecast.

signals_w = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv",
                        index_col="date", parse_dates=True)
gdf_w = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)

SIGNS = {"etf_flow_divergence": -1, "cb_gold_buying": +1, "cb_gold_china": +1,
         "cb_gold_india": +1, "tic_china": -1, "tic_india": -1,
         "cofer_usd_share_chg": -1, "swiss_east_share": +1, "sge_lbma_premium": +1,
         "gdf_ew": +1}
GOLD_ONLY = [c for c in SIGNS if c != "gdf_ew" and c in signals_w.columns]

SIG = signals_w[GOLD_ONLY].resample("ME").last()
SIG["gdf_ew"] = gdf_w["gdf_ew"].resample("ME").last()

centre = SIG.expanding(min_periods=24).median()
scale = (SIG - centre).abs().expanding(min_periods=24).median() * 1.4826
Z = ((SIG - centre) / scale.replace(0, np.nan)).clip(-4, 4)
Z = Z.apply(lambda c: c * SIGNS.get(c.name, +1))

# Composite of the gold-only signals: the GDF restricted to what is genuinely
# gold-specific, which is the form the thesis actually implies.
Z["gold_only_composite"] = Z[GOLD_ONLY].mean(axis=1, skipna=True)

data = pd.DataFrame({"y": spread.shift(-1)}).join(Z).dropna(subset=["y"])
print(f"Signals: {GOLD_ONLY}")

# %%
# --- Predictive screen, one signal at a time ---------------------------------------


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    q, run = np.empty(n), 1.0
    for r in range(n - 1, -1, -1):
        i = order[r]; run = min(run, p[i] * n / (r + 1)); q[i] = run
    return q


rows = []
for period, mask in [("full", data.index == data.index),
                     ("post-2022", data.index >= BREAK_DATE)]:
    for col in list(Z.columns):
        df = data.loc[mask, ["y", col]].dropna()
        if len(df) < 40 or df[col].std() == 0:
            continue
        m = sm.OLS(df["y"], sm.add_constant(df[col])).fit(cov_type="HAC",
                                                          cov_kwds={"maxlags": 6})
        rows.append({"period": period, "signal": col, "n": len(df),
                     "beta_std": float(m.params[col] * df[col].std() / df["y"].std()),
                     "t_HAC": float(m.tvalues[col]), "p_value": float(m.pvalues[col]),
                     "r2": float(m.rsquared)})
screen = pd.DataFrame(rows)
screen["q_fdr"] = screen.groupby("period")["p_value"].transform(lambda s: bh_fdr(s.values))
screen.to_csv(RESULTS_DIR / "relative_value_screen.csv", index=False)

print("\n=== DO GOLD-SPECIFIC SIGNALS PREDICT NEXT MONTH'S GOLD-SILVER SPREAD? ===")
for period in ["full", "post-2022"]:
    block = screen[screen["period"] == period].sort_values("p_value")
    if block.empty:
        continue
    print(f"\n--- {period} (n={block['n'].max()}) ---")
    print(block[["signal", "beta_std", "t_HAC", "p_value", "q_fdr", "r2"]]
          .round(4).to_string(index=False))
    surv = block[block["q_fdr"] < 0.10]
    print(f"  survives FDR: {'none' if surv.empty else ', '.join(surv['signal'])}")

# %%
# --- Walk-forward strategy on the composite ------------------------------------------
# Position sized by the composite z-score, capped, with the sign learned in-sample
# on the expanding window rather than imposed.

preds, dates = [], []
frame = data[["y", "gold_only_composite"]].dropna()
for i in range(MIN_TRAIN, len(frame)):
    train = frame.iloc[:i]
    m = sm.OLS(train["y"], sm.add_constant(train[["gold_only_composite"]])).fit()
    row = sm.add_constant(frame[["gold_only_composite"]], has_constant="add").iloc[[i]]
    preds.append(float(m.predict(row).iloc[0]))
    dates.append(frame.index[i])
pred = pd.Series(preds, index=pd.DatetimeIndex(dates, name="date"))

realised = frame["y"].reindex(pred.index)          # already next-month by construction
raw_signal = frame["gold_only_composite"].reindex(pred.index)


def perf(net: pd.Series, label: str) -> dict:
    net = net.dropna()
    if len(net) < 24:
        return {}
    eq = np.exp(net.cumsum())
    return {"strategy": label, "n": len(net),
            "cagr": float(np.exp(net.sum() / (len(net) / MONTHS)) - 1),
            "volatility": float(net.std() * np.sqrt(MONTHS)),
            "sharpe": float(net.mean() / net.std() * np.sqrt(MONTHS)) if net.std() > 0 else np.nan,
            "max_drawdown": float((eq / eq.cummax() - 1).min())}


def run(position: pd.Series, label: str) -> pd.Series:
    pos = position.reindex(pred.index).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    return (pos * realised - turn * (COST_BPS / 10_000.0)).rename(label)


strategies = {
    "gold_buy_hold": gold_m.reindex(pred.index).rename("g"),
    "spread_passive": run(pd.Series(1.0, index=pred.index), "s"),
    "spread_signal_binary": run((pred > 0).astype(float), "b"),
    "spread_signal_scaled": run(raw_signal.clip(-1.5, 1.5), "c"),
}

out = []
for period, sl in [("full", slice(None)), ("post-2022", slice(BREAK_DATE, None))]:
    for label, series in strategies.items():
        stats = perf(series.loc[sl], label)
        if stats:
            stats["period"] = period
            out.append(stats)
res = pd.DataFrame(out)[["period", "strategy", "n", "cagr", "volatility", "sharpe", "max_drawdown"]]
res.to_csv(RESULTS_DIR / "relative_value_performance.csv", index=False)

print("\n=== RELATIVE-VALUE STRATEGY (monthly, lagged, both legs charged) ===")
for period in ["full", "post-2022"]:
    block = res[res["period"] == period]
    if block.empty:
        continue
    show = block.copy()
    for c in ["cagr", "volatility", "max_drawdown"]:
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    show["sharpe"] = show["sharpe"].round(2)
    print(f"\n--- {period} ---")
    print(show[["strategy", "n", "cagr", "volatility", "sharpe", "max_drawdown"]]
          .to_string(index=False))

print(f"\nSaved to {RESULTS_DIR}")
print("""
A spread Sharpe only counts if the signal beats spread_passive. Beating gold
buy-and-hold on Sharpe alone proves nothing here: the spread has lower volatility
by construction, so a flat spread can post a respectable ratio while earning
almost nothing. Compare within the spread column, not across it.
""")
