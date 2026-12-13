# %% [markdown]
# # 24 - Can the sell side be turned into a forecast?
#
# Script 22-23 established the mechanism: after February 2022 the price elasticity
# of recycling supply fell from +1.30 to +0.45 (p = 0.0022) while the demand side
# did not break (p = 0.758). Holders raised their reservation price. That elasticity
# also explains 15.7% of the structural decoupling residual (p = 0.0031).
#
# All of that is **contemporaneous attribution**. The obvious next question is
# whether the same channel can be observed early enough to forecast.
#
# ## The objection, stated before the test
#
# If holders' reluctance to sell is visible in a *price* - a local premium, say -
# then it is already in the gold price. There is nothing left to predict. Six
# earlier attempts in this project died on exactly this.
#
# ## The argument for trying anyway
#
# Reservation price is a **state**, not a flow, and states persist. Every one of the
# fifteen GDF signals measured a flow, which is why none of them had any reason to
# lead. If the market re-prices a change of state slowly, a persistent state
# variable can lead. That is a different mechanism, not a seventh guess.
#
# ## The prediction, fixed before estimation
#
# **Lower sell-side pressure - holders less willing to part with metal - should
# precede higher gold returns.** So the index enters with a negative coefficient on
# selling pressure, or equivalently a positive one on reluctance.
#
# What would falsify it: nothing surviving FDR, or a sign flip.
#
# ## Point-in-time discipline
#
#   * Chinese premium only, from 19 April 2016 (consistent construction), never the
#     Indian series - that one was retroactively restated in January 2025 and using
#     it to forecast anything before then is look-ahead.
#   * ETF holdings from CRSP, which is as-reported.
#   * Every predictor lagged; walk-forward where a model is fitted.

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

BREAK = pd.Timestamp("2022-02-28")
HAC = 6

# %%
# --- Building blocks -------------------------------------------------------------------

prem = fetch_local_gold_premium("china").resample("ME").mean()          # daily -> monthly
gold_m = np.log(fetch_lbma_gold_pm().resample("ME").last()).diff()

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
etf = signals["etf_flow_divergence"].resample("ME").last()

# Reluctance to sell, as two independent observables:
#   * a HIGH local premium means metal is hard to source at the international price
#   * ETF holdings falling means institutional holders ARE selling, so reluctance is low
X = pd.DataFrame({"prem_level": prem, "prem_chg12": prem - prem.rolling(12).mean(),
                  "etf": etf})

# Standardise on an expanding window so nothing uses statistics it has not yet earned.
Z = (X - X.expanding(min_periods=24).mean()) / X.expanding(min_periods=24).std()
Z["reluctance"] = Z[["prem_level", "etf"]].mean(axis=1, skipna=True)

print(f"Premium: {prem.index.min().date()} -> {prem.index.max().date()} ({prem.notna().sum()} months)")
print(f"ETF:     {etf.dropna().index.min().date()} -> {etf.dropna().index.max().date()}")

# %%
# --- The structural residual, as the second target ---------------------------------------

ry = fetch_fred_series("DFII10").resample("ME").last()
n10 = fetch_fred_series("DGS10").resample("ME").last()
n2 = fetch_fred_series("DGS2").resample("ME").last()
dx = fetch_fred_series("DTWEXBGS").resample("ME").last()
vx = fetch_fred_series("VIXCLS").resample("ME").last()
M = pd.DataFrame({"d_ry": ry.diff(), "d_be": (n10 - ry).diff(), "d_fx": np.log(dx).diff(),
                  "d_cv": (n10 - n2).diff(), "d_vx": np.log(vx).diff()})
mp = M.join(gold_m.rename("r")).dropna()
pre = mp.loc[mp.index < BREAK]
fz = sm.OLS(pre["r"], sm.add_constant(pre[list(M.columns)])).fit()
resid = (mp["r"] - fz.predict(sm.add_constant(mp[list(M.columns)], has_constant="add"))
         ).rename("residual")


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q, run = np.empty(n), 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]; run = min(run, p[i] * n / (r + 1)); q[i] = run
    return q


# %%
# --- Predictive screen: every predictor lagged one month ---------------------------------

TARGETS = {"gold_return": gold_m, "decoupling_residual": resid}
PREDICTORS = ["prem_level", "prem_chg12", "etf", "reluctance"]

rows = []
for tname, target in TARGETS.items():
    for col in PREDICTORS:
        for period in ["full", "post-2022"]:
            y = target.copy()
            mask = (y.index == y.index) if period == "full" else (y.index >= BREAK)
            df = pd.DataFrame({"y": y[mask], "x": Z[col].shift(1).reindex(y.index)[mask]}).dropna()
            if len(df) < 30 or df["x"].std() == 0:
                continue
            m = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(
                cov_type="HAC", cov_kwds={"maxlags": HAC})
            rows.append({"target": tname, "signal": col, "period": period, "n": len(df),
                         "beta_std": float(m.params["x"] * df["x"].std() / df["y"].std()),
                         "t_HAC": float(m.tvalues["x"]), "p_value": float(m.pvalues["x"]),
                         "r2": float(m.rsquared)})

res = pd.DataFrame(rows)
res["q_fdr"] = res.groupby(["target", "period"])["p_value"].transform(lambda s: bh_fdr(s.values))
res.to_csv(RESULTS_DIR / "sell_side_signal.csv", index=False)

print("\n=== DOES SELL-SIDE RELUCTANCE PREDICT NEXT MONTH? ===")
print("prediction: POSITIVE beta - more reluctance now, higher return next month\n")
for tname in TARGETS:
    for period in ["full", "post-2022"]:
        blk = res[(res["target"] == tname) & (res["period"] == period)].sort_values("p_value")
        if blk.empty:
            continue
        print(f"--- {tname} / {period} (n={blk['n'].max()}) ---")
        print(blk[["signal", "beta_std", "t_HAC", "p_value", "q_fdr", "r2"]]
              .round(4).to_string(index=False))
        surv = blk[blk["q_fdr"] < 0.10]
        print(f"  survives FDR: {'none' if surv.empty else ', '.join(surv['signal'])}\n")

# %%
# --- If anything survives, is it tradable? -----------------------------------------------
# Positions lagged, excess returns, costs charged - the conventions the earlier
# scripts had to be corrected for.

rf = (fetch_fred_series("DGS3MO").resample("ME").last().ffill() / 100.0) / 12.0
xs = (gold_m - rf.reindex(gold_m.index)).dropna()
pos = Z["reluctance"].clip(-1.5, 1.5).shift(1).reindex(xs.index).fillna(0.0)
turn = pos.diff().abs().fillna(pos.abs())
net = (pos * xs - turn * (10.0 / 10_000.0)).dropna()

print("=== IF TRADED (monthly, lagged, excess of T-bills, 10bp costs) ===")
for lbl, sl in [("full", slice(None)), ("post-2022", slice(BREAK, None))]:
    s = net.loc[sl].dropna()
    b = xs.loc[sl].dropna()
    if len(s) < 24:
        continue
    print(f"  {lbl:10s} signal Sharpe={s.mean()/s.std()*np.sqrt(12):+.2f}   "
          f"gold buy-and-hold={b.mean()/b.std()*np.sqrt(12):+.2f}   "
          f"avg position={pos.loc[sl].mean():+.2f}  n={len(s)}")

print(f"\nSaved: {RESULTS_DIR / 'sell_side_signal.csv'}")
print("""
READING THIS
  The prediction was a POSITIVE beta on reluctance. A negative one, or nothing
  surviving FDR, means the reservation-price channel is observable but not
  forecastable - which would be the seventh such result and would settle the
  question rather than leave it open.
""")
