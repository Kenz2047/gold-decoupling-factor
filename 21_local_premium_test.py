# %% [markdown]
# # 21 - The pre-registered test: does the Chinese local premium explain the decoupling?
#
# ## Why this one was named before it was run
#
# Twenty scripts produced five apparent results that all died under a proper test.
# The pattern was always the same: a signal was tried because the previous one
# failed, so the search itself became the biggest threat to the project's validity.
#
# This test is different only in that the hypothesis was stated in full before the
# data was loaded. The reasoning was:
#
#   1. Every demand signal in this project depends on somebody choosing to report a
#      quantity. The World Gold Council's own figures put IMF-reported central-bank
#      holdings at **22-34%** of its estimate of official demand, so two-thirds of
#      the mechanism is invisible to the data.
#   2. A local **price premium** is not a report. It exists because buyers pay above
#      the international price to obtain metal, and it is observable daily whether
#      or not anyone declares anything.
#   3. Goldhub's series shows the Chinese premium quadrupling after 2022 while the
#      Indian one flips to a discount - a divergence exactly contemporaneous with
#      the decoupling.
#
# So the prediction is specific: **the Chinese premium should be associated with
# the structural residual, and more strongly after February 2022 than before.**
#
# ## What would make this a failure
#
# No association surviving FDR, or an association that does not strengthen after
# 2022. Both are reportable. Stating them here is the point.
#
# ## Limitations carried from the source
#
#   * The series is a **5-day moving average**: smoothed, and slightly lagged.
#   * The WGC calls it *"a directional and indicative gauge, not a trading metric"*.
#   * The **Indian** series was retroactively restated in January 2025, so it is
#     used only for contemporaneous attribution, never as a predictor. The Chinese
#     series carries no such note and is the primary variable.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_sources import (
    fetch_fred_series,
    fetch_lbma_gold_pm,
    fetch_local_gold_premium,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2022-02-28")
HAC_LAGS = 6

# %%
# --- The structural residual, pure macro, frozen pre-2022 ----------------------------
# No gold momentum term: it is the dependent variable's own persistence, and
# including it understated the decoupling by roughly 40% in script 15.

real_yield = fetch_fred_series("DFII10").resample("ME").last()
nominal_10y = fetch_fred_series("DGS10").resample("ME").last()
nominal_2y = fetch_fred_series("DGS2").resample("ME").last()
dollar = fetch_fred_series("DTWEXBGS").resample("ME").last()
vix = fetch_fred_series("VIXCLS").resample("ME").last()

MACRO = pd.DataFrame({
    "d_real_yield": real_yield.diff(),
    "d_breakeven": (nominal_10y - real_yield).diff(),
    "d_dollar": np.log(dollar).diff(),
    "d_curve": (nominal_10y - nominal_2y).diff(),
    "d_vix": np.log(vix).diff(),
})
COLS = list(MACRO.columns)

gold_ret = np.log(fetch_lbma_gold_pm().resample("ME").last()).diff()
panel = MACRO.join(gold_ret.rename("r")).dropna()
pre = panel.loc[panel.index < BREAK_DATE]
frozen = sm.OLS(pre["r"], sm.add_constant(pre[COLS])).fit()
resid = (panel["r"] - frozen.predict(sm.add_constant(panel[COLS], has_constant="add"))
         ).rename("d_struct")

post = resid.loc[resid.index >= BREAK_DATE]
m = sm.OLS(post.values, np.ones(len(post))).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
print(f"Structural residual: pre-2022 R2={frozen.rsquared:.3f}, "
      f"post-2022 decoupling={post.mean()*12:+.2%}/yr (t={m.tvalues[0]:+.2f}, p={m.pvalues[0]:.4f})")

# %%
# --- The premium, in levels and changes ----------------------------------------------
# Levels because the hypothesis is about a standing condition - persistent buying
# pressure in the largest consumer market. Changes because a surge in that pressure
# is the news component. Both are reported; neither is chosen after the fact.

prem_cn = fetch_local_gold_premium("china").resample("ME").mean()
prem_in = fetch_local_gold_premium("india").resample("ME").mean()

X = pd.DataFrame({
    "cn_level": prem_cn,
    "cn_chg": prem_cn.diff(),
    "cn_chg12": prem_cn - prem_cn.rolling(12).mean(),
    "in_level": prem_in,
    "in_chg": prem_in.diff(),
    "cn_minus_in": prem_cn - prem_in,
})

# The project's existing proxy, for comparison: it starts only in December 2016.
signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
X["sge_existing"] = signals["sge_lbma_premium"].resample("ME").last()

print(f"\nPremium coverage: China {prem_cn.index.min().date()} -> {prem_cn.index.max().date()} "
      f"({prem_cn.notna().sum()} months) | India {prem_in.index.min().date()} "
      f"({prem_in.notna().sum()} months) | existing SGE proxy "
      f"({X['sge_existing'].notna().sum()} months)")

print("\n=== THE PREMIUM ITSELF, BEFORE ANY REGRESSION ===")
for name, s in [("China", prem_cn), ("India", prem_in)]:
    a, b = s.loc[s.index < BREAK_DATE], s.loc[s.index >= BREAK_DATE]
    t = sm.OLS(pd.concat([a, b]).values,
               sm.add_constant((pd.concat([a, b]).index >= BREAK_DATE).astype(float))
               ).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    print(f"  {name:6s} pre {a.mean():+6.2f} $/oz (n={len(a)})  ->  post {b.mean():+6.2f} (n={len(b)})  "
          f"shift t={t.tvalues[1]:+.2f}, p={t.pvalues[1]:.4f}")


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q, run = np.empty(n), 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]; run = min(run, p[i] * n / (r + 1)); q[i] = run
    return q


# %%
# --- Test A: contemporaneous attribution -----------------------------------------------

rows = []
for col in X.columns:
    for period in ["pre-2022", "post-2022"]:
        mask = (resid.index < BREAK_DATE) if period == "pre-2022" else (resid.index >= BREAK_DATE)
        df = pd.DataFrame({"y": resid[mask], "x": X[col].reindex(resid.index)[mask]}).dropna()
        if len(df) < 24 or df["x"].std() == 0:
            continue
        mm = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(cov_type="HAC",
                                                           cov_kwds={"maxlags": HAC_LAGS})
        rows.append({"test": "A_contemporaneous", "signal": col, "period": period, "n": len(df),
                     "beta_std": float(mm.params["x"] * df["x"].std() / df["y"].std()),
                     "t_HAC": float(mm.tvalues["x"]), "p_value": float(mm.pvalues["x"]),
                     "r2": float(mm.rsquared)})

# %%
# --- Test B: predictive, Chinese series only ---------------------------------------------
# India is excluded here on purpose: its history was restated in 2025, so using it
# to predict pre-2025 returns would be look-ahead.

for col in ["cn_level", "cn_chg", "cn_chg12"]:
    for period in ["full", "post-2022"]:
        mask = (resid.index == resid.index) if period == "full" else (resid.index >= BREAK_DATE)
        df = pd.DataFrame({"y": resid[mask],
                           "x": X[col].shift(1).reindex(resid.index)[mask]}).dropna()
        if len(df) < 30 or df["x"].std() == 0:
            continue
        mm = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(cov_type="HAC",
                                                           cov_kwds={"maxlags": HAC_LAGS})
        rows.append({"test": "B_predictive", "signal": col, "period": period, "n": len(df),
                     "beta_std": float(mm.params["x"] * df["x"].std() / df["y"].std()),
                     "t_HAC": float(mm.tvalues["x"]), "p_value": float(mm.pvalues["x"]),
                     "r2": float(mm.rsquared)})

res = pd.DataFrame(rows)
res["q_fdr"] = res.groupby(["test", "period"])["p_value"].transform(lambda s: bh_fdr(s.values))
res.to_csv(RESULTS_DIR / "local_premium_test.csv", index=False)

for test in ["A_contemporaneous", "B_predictive"]:
    block = res[res["test"] == test]
    if block.empty:
        continue
    print(f"\n=== {test} ===")
    for period in block["period"].unique():
        sub = block[block["period"] == period].sort_values("p_value")
        print(f"\n--- {period} (n={sub['n'].max()}) ---")
        print(sub[["signal", "beta_std", "t_HAC", "p_value", "q_fdr", "r2"]]
              .round(4).to_string(index=False))
        surv = sub[sub["q_fdr"] < 0.10]
        print(f"  survives FDR: {'none' if surv.empty else ', '.join(surv['signal'])}")

# %%
# --- The interaction: did the relationship strengthen after Feb 2022? --------------------
# This is the actual pre-registered prediction, and the subsample comparison above
# only gestures at it.

print("\n=== DID THE ASSOCIATION STRENGTHEN AFTER FEB-2022? ===")
for col in ["cn_level", "cn_chg12"]:
    df = pd.DataFrame({"y": resid, "x": X[col].reindex(resid.index)}).dropna()
    df["post"] = (df.index >= BREAK_DATE).astype(float)
    df["x_post"] = df["x"] * df["post"]
    mm = sm.OLS(df["y"], sm.add_constant(df[["x", "post", "x_post"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    print(f"  {col:10s} n={len(df):3d}  beta_pre={mm.params['x']:+.5f}  "
          f"delta_post={mm.params['x_post']:+.5f}  t={mm.tvalues['x_post']:+.2f}  "
          f"p={mm.pvalues['x_post']:.4f}")

print(f"\nSaved: {RESULTS_DIR / 'local_premium_test.csv'}")
print("""
READING THIS
  The pre-registered prediction was: the Chinese premium is associated with the
  structural residual, and more strongly after February 2022. The interaction
  p-value above is the test of that claim - not the subsample R-squareds, which
  differ in sample size and cannot be compared directly.
""")
