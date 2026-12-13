# %% [markdown]
# # 02c - Data Audit and Corrected Re-run
#
# Audit triggered by a data-provenance check. Two issues were found in the
# earlier monthly dataset:
#
#   1. **Source mislabelled.** The open "gold-prices" dataset is sourced from the
#      World Bank Commodity Markets "Pink Sheet" (1960+), NOT directly from the
#      LBMA as previously commented. The Pink Sheet gold quote is itself based on
#      the London fixing, but that is a second-hand description and is corrected
#      here.
#   2. **Time-aggregation mismatch (material).** That series is a MONTHLY
#      AVERAGE of daily prices dated at month-start, but it was being regressed
#      against a MONTH-END real yield. Empirical check over 240 overlapping
#      months: mean abs. error vs month-average = $1.65 (corr of changes 0.998)
#      vs month-end = $25.92 (corr 0.627). Time-averaging one side only both
#      attenuates the contemporaneous correlation and induces artificial
#      autocorrelation in first differences (Working, 1960), which directly
#      biases the returns regressions the earlier conclusions rested on.
#
# This script rebuilds the dataset under two INTERNALLY CONSISTENT alignments
# and re-runs every test on both:
#
#   A. MONTH-END gold vs MONTH-END real yield  (correct point-in-time alignment;
#      preferred for returns//tradability. Requires daily gold -> from 2000.)
#   B. MONTH-AVERAGE gold vs MONTH-AVERAGE real yield  (consistent averaging on
#      both sides; keeps the longer history.)
#
# If both alignments agree, the conclusion is robust. If they disagree, A wins
# for any return-based claim.

# %%
from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import yfinance as yf
from statsmodels.tsa.stattools import adfuller, coint

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
for d in (CLEAN_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
FED_TIPS_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv"

# %%
# --- Fetch primary sources (daily where possible, so WE control aggregation) ---

LBMA_GOLD_PM_URL = "https://prices.lbma.org.uk/json/gold_pm.json"


def fetch_lbma_gold_pm() -> pd.Series:
    """Official LBMA Gold Price PM (USD/troy oz), daily, from 1968.

    This is the physical gold market's benchmark fixing - the same "London gold
    price" Erb & Harvey (2013) use - published by LBMA and administered by ICE
    Benchmark Administration. Served as JSON behind LBMA's public price page.
    Each record is {"d": date, "v": [USD, GBP, EUR]}.

    NOTE: LBMA states that a licence from IBA is required for real-time or
    historical benchmark data used for pricing and valuation activities. Use
    here is academic, with attribution; cite LBMA/IBA as the source.
    """
    resp = requests.get(LBMA_GOLD_PM_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    resp.raise_for_status()
    records = resp.json()
    s = pd.Series(
        {pd.Timestamp(r["d"]): r["v"][0] for r in records if r.get("v") and r["v"][0] is not None}
    ).sort_index()
    s.index.name = "date"
    return s.rename("gold_lbma_pm")


print("=== SOURCE PROVENANCE ===")
print("Gold (daily)      : LBMA Gold Price PM (USD/oz), administered by ICE Benchmark")
print("                    Administration - the physical market's benchmark fixing,")
print("                    i.e. the same 'London gold price' used by Erb & Harvey.")
print("                    Cross-validated below against Yahoo GC=F COMEX futures.")
print("Real yield (daily): Federal Reserve Board, Gurkaynak-Sack-Wright fitted TIPS")
print("                    curve, series TIPSY10 (10Y zero-coupon real yield)")
print("CPI (monthly)     : FRED CPIAUCSL (CPI-U, seasonally adjusted). Inherently a")
print("                    monthly average - used identically in both alignments.")

# Daily gold: LBMA benchmark is primary; Yahoo GC=F kept only for cross-validation.
gold_d = fetch_lbma_gold_pm()
gold_yahoo = yf.download("GC=F", start="1999-01-01", progress=False, auto_adjust=True)
if isinstance(gold_yahoo.columns, pd.MultiIndex):
    gold_yahoo.columns = gold_yahoo.columns.get_level_values(0)
gold_yahoo = gold_yahoo["Close"].dropna()

_x = pd.DataFrame({"lbma": gold_d.resample("ME").last(),
                   "gcf": gold_yahoo.resample("ME").last()}).dropna()
print(f"\nCROSS-VALIDATION LBMA vs COMEX futures ({len(_x)} month-ends): "
      f"mean abs diff = {((_x.lbma - _x.gcf).abs() / _x.gcf * 100).mean():.2f}%, "
      f"return corr = {_x.pct_change().dropna().corr().iloc[0, 1]:.3f}")

# Daily real yield
resp = requests.get(FED_TIPS_URL, timeout=60)
resp.raise_for_status()
lines = resp.text.splitlines()
hdr = next(i for i, l in enumerate(lines) if l.startswith("Date,"))
tips = pd.read_csv(StringIO("\n".join(lines[hdr:])))
tips["Date"] = pd.to_datetime(tips["Date"])
ry_d = pd.to_numeric(tips.set_index("Date")["TIPSY10"], errors="coerce").dropna()
ry_d.index.name = "date"

# CPI monthly
r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                 params={"id": "CPIAUCSL", "cosd": "1997-01-01"}, timeout=30)
r.raise_for_status()
cpi = pd.read_csv(StringIO(r.text)).rename(columns={"observation_date": "date"})
cpi["date"] = pd.to_datetime(cpi["date"])
cpi = cpi.set_index("date")["CPIAUCSL"].astype(float)

print(f"\nDaily gold      : {gold_d.index.min().date()} -> {gold_d.index.max().date()} ({len(gold_d)} obs)")
print(f"Daily real yield: {ry_d.index.min().date()} -> {ry_d.index.max().date()} ({len(ry_d)} obs)")

# %%
# --- Sanity checks against known historical values -----------------------------

print("\n=== SANITY CHECKS (gold, known reference points) ===")
# Bounds are on MONTH-END values (not intra-month peaks): gold peaked at ~1874
# on 2 Sep 2011 but closed the month at ~1620 after the late-September selloff.
checks = [
    ("1980-01", 500, 900, "1980 inflation spike"),
    ("1999-08", 250, 290, "20-year low"),
    ("2011-09", 1500, 1800, "post-GFC, month-end after selloff"),
    ("2015-12", 1000, 1150, "trough ~1060"),
    ("2020-08", 1900, 2100, "COVID peak"),
]
gm_end = gold_d.resample("ME").last()
for period, lo, hi, note in checks:
    v = gm_end.loc[gm_end.index.to_period("M") == pd.Period(period)]
    val = float(v.iloc[0]) if len(v) else float("nan")
    ok = "OK" if lo <= val <= hi else "!! CHECK"
    print(f"  {period}: {val:8.1f}  expected {lo}-{hi} ({note})  [{ok}]")

print("\n=== SANITY CHECK: TIPSY10 vs FRED DFII10 (independent source) ===")
r2 = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                  params={"id": "DFII10", "cosd": "2003-01-01"}, timeout=30)
dfii = pd.read_csv(StringIO(r2.text)).rename(columns={"observation_date": "date"})
dfii["date"] = pd.to_datetime(dfii["date"])
dfii = pd.to_numeric(dfii.set_index("date")["DFII10"], errors="coerce").dropna()
both = pd.DataFrame({"gsw": ry_d, "fred": dfii}).dropna()
print(f"  Overlap {len(both)} daily obs | correlation = {both['gsw'].corr(both['fred']):.4f}"
      f" | mean abs diff = {(both['gsw'] - both['fred']).abs().mean():.3f} pp")

# %%
# --- Build the two internally consistent alignments ----------------------------


def build(alignment: str) -> pd.DataFrame:
    """alignment='end' -> month-end both sides; 'avg' -> month-average both sides."""
    if alignment == "end":
        g, y = gold_d.resample("ME").last(), ry_d.resample("ME").last()
    else:
        g, y = gold_d.resample("ME").mean(), ry_d.resample("ME").mean()
    c = cpi.resample("ME").last()
    df = pd.DataFrame({"gold": g, "real_yield_10y": y, "cpi": c}).dropna()
    df["log_real_gold"] = np.log(df["gold"] * (df["cpi"].iloc[-1] / df["cpi"]))
    return df[["log_real_gold", "real_yield_10y"]]


datasets = {"A_month_END": build("end"), "B_month_AVG": build("avg")}
for k, v in datasets.items():
    print(f"\n{k}: {v.index.min().date()} -> {v.index.max().date()} ({len(v)} obs)")
    v.to_csv(CLEAN_DIR / f"erb_harvey_monthly_{k}.csv")

# %%
# --- Re-run all tests on both alignments ---------------------------------------

rows = []
for name, df in datasets.items():
    pre = df.loc[df.index < BREAK_DATE]
    post = df.loc[df.index >= BREAK_DATE]

    print("\n" + "=" * 72)
    print(f"ALIGNMENT {name}  (n={len(df)}, pre={len(pre)}, post={len(post)})")
    print("=" * 72)

    # ADF
    print("\n-- ADF unit-root (p>0.05 => non-stationary) --")
    for lbl, s in [("log real gold (levels)", df["log_real_gold"]),
                   ("real yield (levels)", df["real_yield_10y"]),
                   ("log real gold (diff)", df["log_real_gold"].diff()),
                   ("real yield (diff)", df["real_yield_10y"].diff())]:
        p = adfuller(s.dropna(), autolag="AIC")[1]
        print(f"   {lbl:26s} p={p:.4f}  {'non-stationary' if p > 0.05 else 'stationary'}")

    # Cointegration
    print("\n-- Engle-Granger cointegration (p<0.05 => genuine long-run link) --")
    for lbl, d_ in [("full", df), ("pre-2022", pre), ("post-2022", post)]:
        stat, p, _ = coint(d_["log_real_gold"], d_["real_yield_10y"])
        print(f"   {lbl:10s} n={len(d_):4d}  p={p:.4f}  "
              f"{'COINTEGRATED' if p < 0.05 else 'not cointegrated'}")
        rows.append({"alignment": name, "test": "cointegration", "period": lbl,
                     "n": len(d_), "stat": stat, "p_value": p})

    # Levels and differences regressions
    for spec, transform in [("LEVELS", lambda x: x), ("DIFFERENCES", lambda x: x.diff().dropna())]:
        print(f"\n-- {spec} regression: log real gold ~ real yield --")
        for lbl, d_ in [("full", df), ("pre-2022", pre), ("post-2022", post)]:
            s = transform(d_)
            m = sm.OLS(s["log_real_gold"], sm.add_constant(s[["real_yield_10y"]])).fit()
            b, t, r2 = m.params["real_yield_10y"], m.tvalues["real_yield_10y"], m.rsquared
            print(f"   {lbl:10s} n={int(m.nobs):4d}  slope={b * 100:+7.1f}%/pp  t={t:+6.2f}  R2={r2:.3f}")
            rows.append({"alignment": name, "test": spec, "period": lbl, "n": int(m.nobs),
                         "slope_pct_per_pp": b * 100, "t_stat": t, "r_squared": r2})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "audit_corrected_results.csv", index=False)
print(f"\n\nSaved: {RESULTS_DIR / 'audit_corrected_results.csv'}")
print("\nPublished benchmark for comparison (Chicago Fed, 2021): ~ -3.4% per +1pp")
