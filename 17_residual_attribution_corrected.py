# %% [markdown]
# # 17 - Residual attribution, done correctly
#
# Script 15 concluded that no alternative family explains the post-2022
# decoupling. That conclusion rested on three construction errors, each of which
# works in the direction of destroying the result before it can be measured.
#
# ## Error 1: gold's own momentum was inside the "macro" model
#
# The frozen model included `mom_12m`, a 12-month gold price change. That is not a
# macro driver, it is the dependent variable's own persistence. Removing it from
# the residual removes precisely the slow, persistent, unexplained strength the
# thesis is about. The macro benchmark here is therefore **pure macro**: real
# yields, breakevens, the dollar, the curve, and equity volatility. The old
# specification is retained alongside it so the difference is visible rather than
# asserted.
#
# ## Error 2: release-lagged signals were used for contemporaneous attribution
#
# `03_gdf_signals.py` activates every signal on its PUBLICATION date, which is
# correct for forecasting and wrong for attribution. COFER carries a 100-day lag,
# Treasury holdings 45, official gold 30. Script 15 was therefore matching
# January's reserve data against April's residual and calling it contemporaneous.
# Here each signal is shifted BACK by its own release lag to recover
# economic-period dating - legitimate only because nothing in this script is a
# forecast.
#
# ## Error 3: family averaging cancelled opposite-signed members
#
# Averaging `cb_gold_buying` against `tic_china` inside one factor sets a genuine
# +0.3 and -0.3 to zero. Individual signals are tested first here; families are
# reported second, as a summary rather than as the primary unit.
#
# ## One further design point
#
# A level shift should not be tested at monthly noise frequency. The residual is
# aggregated over 1, 3 and 12 months; overlapping windows are reported with their
# effective sample size, never their nominal one.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_sources import fetch_fred_series, fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2022-02-28")
HAC_LAGS = 6

# Release lags applied in script 03, undone here to recover economic-period dating.
RELEASE_LAG_DAYS = {
    "cofer_usd_share_chg": 100, "tic_china": 45, "tic_india": 45,
    "cb_gold_buying": 30, "cb_gold_china": 30, "cb_gold_india": 30,
    "swiss_east_share": 25, "cftc_positioning": 3,
    "swap_spread": 1, "sge_lbma_premium": 1, "etf_flow_divergence": 1,
    "gpr": 0, "news_volume": 0, "news_sentiment": 0, "india_demand_season": 0,
}

# %%
# --- Macro panel, two specifications ---------------------------------------------

gold = fetch_lbma_gold_pm().resample("ME").last()
gold_ret = np.log(gold).diff().rename("gold_ret")

real_yield = fetch_fred_series("DFII10").resample("ME").last()
nominal_10y = fetch_fred_series("DGS10").resample("ME").last()
nominal_2y = fetch_fred_series("DGS2").resample("ME").last()
dollar = fetch_fred_series("DTWEXBGS").resample("ME").last()
vix = fetch_fred_series("VIXCLS").resample("ME").last()

macro = pd.DataFrame({
    "d_real_yield": real_yield.diff(),
    "d_breakeven": (nominal_10y - real_yield).diff(),
    "d_dollar": np.log(dollar).diff(),
    "d_curve": (nominal_10y - nominal_2y).diff(),
    "d_vix": np.log(vix).diff(),
    "mom_12m": np.log(gold).diff(12),
})
panel = macro.join(gold_ret).dropna()

SPECS = {
    "pure_macro": ["d_real_yield", "d_breakeven", "d_dollar", "d_curve", "d_vix"],
    "macro_plus_momentum": list(macro.columns),   # script 15's specification
}

residuals = {}
print("=== FROZEN MACRO MODELS (fitted only on months before Feb-2022) ===")
for name, cols in SPECS.items():
    pre = panel.loc[panel.index < BREAK_DATE]
    fit = sm.OLS(pre["gold_ret"], sm.add_constant(pre[cols])).fit()
    resid = (panel["gold_ret"]
             - fit.predict(sm.add_constant(panel[cols], has_constant="add")))
    residuals[name] = resid.rename(name)
    post = resid.loc[resid.index >= BREAK_DATE]
    m = sm.OLS(post.values, np.ones(len(post))).fit(cov_type="HAC",
                                                    cov_kwds={"maxlags": HAC_LAGS})
    print(f"  {name:22s} in-sample R2={fit.rsquared:.3f}   "
          f"post-2022 decoupling={post.mean()*12:+.2%}/yr  "
          f"(t={m.tvalues[0]:+.2f}, p={m.pvalues[0]:.4f})")

# %%
# --- Signals on economic-period dating -------------------------------------------

signals_w = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv",
                        index_col="date", parse_dates=True)
gdf_w = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv",
                    index_col="date", parse_dates=True)

# Shift each signal back onto the period it describes rather than the date it was
# published. Legitimate here ONLY because this script forecasts nothing.
undone = {}
for col in signals_w.columns:
    lag = RELEASE_LAG_DAYS.get(col, 0)
    s = signals_w[col].copy()
    if lag:
        s.index = s.index - pd.Timedelta(days=lag)
    undone[col] = s.resample("ME").last()
signals_m = pd.DataFrame(undone)
signals_m["gdf_ew"] = gdf_w["gdf_ew"].resample("ME").last()

# Robust standardisation, expanding: the statistic at month t uses months 0..t.
centre = signals_m.expanding(min_periods=24).median()
scale = (signals_m - centre).abs().expanding(min_periods=24).median() * 1.4826
Z = ((signals_m - centre) / scale.replace(0, np.nan)).clip(-4, 4)

SIGNS = {"gpr": +1, "etf_flow_divergence": -1, "swap_spread": +1,
         "cftc_positioning": +1, "cb_gold_buying": +1, "cb_gold_china": +1,
         "cb_gold_india": +1, "tic_china": -1, "tic_india": -1,
         "cofer_usd_share_chg": -1, "news_volume": +1, "news_sentiment": -1,
         "swiss_east_share": +1, "sge_lbma_premium": +1, "india_demand_season": +1,
         "gdf_ew": +1}
Z = Z.apply(lambda c: c * SIGNS.get(c.name, +1))

FAMILIES = {
    "official_demand": ["cb_gold_buying", "cofer_usd_share_chg", "tic_china", "tic_india"],
    "investment_flows": ["etf_flow_divergence", "cftc_positioning"],
    "physical_asian": ["swiss_east_share", "sge_lbma_premium", "india_demand_season"],
    "geopolitical": ["gpr", "news_volume", "news_sentiment"],
}
for fam, members in FAMILIES.items():
    have = [m for m in members if m in Z.columns]
    Z[f"FAM_{fam}"] = Z[have].mean(axis=1, skipna=True)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q, running = np.empty(n), 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        running = min(running, p[i] * n / (rank + 1))
        q[i] = running
    return q


# %%
# --- Univariate attribution, every signal, every horizon --------------------------
# Each signal alone against the residual. Univariate keeps degrees of freedom
# intact on 54 post-2022 months, and the multiple-testing burden is handled
# explicitly by FDR rather than by pretending only one test was run.

INDIVIDUAL = [c for c in Z.columns if not c.startswith("FAM_") and c != "gdf_ew"]
TESTED = INDIVIDUAL + [c for c in Z.columns if c.startswith("FAM_")] + ["gdf_ew"]

rows = []
for spec_name, resid in residuals.items():
    for horizon in [1, 3, 12]:
        y_all = resid.rolling(horizon).sum() if horizon > 1 else resid
        for period in ["pre-2022", "post-2022"]:
            mask = (y_all.index < BREAK_DATE) if period == "pre-2022" else (y_all.index >= BREAK_DATE)
            for sig in TESTED:
                df = pd.DataFrame({"y": y_all[mask], "x": Z[sig].reindex(y_all.index)[mask]}).dropna()
                n_eff = len(df) / horizon
                if n_eff < 15:
                    continue
                m = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(
                    cov_type="HAC", cov_kwds={"maxlags": max(HAC_LAGS, horizon)})
                rows.append({
                    "macro_spec": spec_name, "horizon_m": horizon, "period": period,
                    "signal": sig, "n": len(df), "n_effective": int(n_eff),
                    "beta_std": float(m.params["x"] * df["x"].std() / df["y"].std()),
                    "t_HAC": float(m.tvalues["x"]), "p_value": float(m.pvalues["x"]),
                    "r2": float(m.rsquared)})

uni = pd.DataFrame(rows)
# FDR is applied WITHIN each (spec, horizon, period) family of tests, which is the
# set of hypotheses actually being screened together.
uni["q_fdr"] = (uni.groupby(["macro_spec", "horizon_m", "period"])["p_value"]
                .transform(lambda s: bh_fdr(s.values)))
uni.to_csv(RESULTS_DIR / "residual_attribution_univariate.csv", index=False)

print(f"\n=== UNIVARIATE ATTRIBUTION: {len(uni)} tests run ===")
print("Reporting everything that survives FDR at q < 0.10.\n")
survivors = uni[uni["q_fdr"] < 0.10].sort_values(["macro_spec", "period", "q_fdr"])
if survivors.empty:
    print("  NOTHING survives FDR anywhere.")
else:
    for spec in survivors["macro_spec"].unique():
        block = survivors[survivors["macro_spec"] == spec]
        print(f"--- {spec} ---")
        print(block[["period", "horizon_m", "signal", "n_effective",
                     "beta_std", "t_HAC", "p_value", "q_fdr", "r2"]]
              .round(4).to_string(index=False))
        print()

# %%
# --- Does the specification change the answer? -------------------------------------

print("=== DOES REMOVING GOLD MOMENTUM FROM THE MACRO MODEL MATTER? ===")
comp = (uni[(uni["period"] == "post-2022") & (uni["horizon_m"] == 12)]
        .pivot_table(index="signal", columns="macro_spec", values="beta_std"))
if not comp.empty:
    comp["change"] = comp.get("pure_macro", np.nan) - comp.get("macro_plus_momentum", np.nan)
    print("\nStandardised beta on the 12-month residual, post-2022:")
    print(comp.round(3).sort_values("pure_macro", key=abs, ascending=False).to_string())

# %%
# --- Restricted multivariate: only what survived, post-2022 --------------------------
# Selecting regressors on the same data that then evaluates them is biased; this is
# reported as a description of the surviving set, not as an independent test.

best = (uni[(uni["macro_spec"] == "pure_macro") & (uni["period"] == "post-2022")
            & (uni["horizon_m"] == 1) & (~uni["signal"].str.startswith("FAM_"))
            & (uni["signal"] != "gdf_ew")]
        .nsmallest(3, "p_value")["signal"].tolist())

if best:
    print(f"\n=== RESTRICTED MODEL, post-2022 monthly, three strongest: {best} ===")
    sub = pd.DataFrame({"y": residuals["pure_macro"]}).join(Z[best]).dropna()
    sub = sub.loc[sub.index >= BREAK_DATE]
    if len(sub) > 20:
        m = sm.OLS(sub["y"], sm.add_constant(sub[best])).fit(
            cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
        print(f"  n={len(sub)}   R2={m.rsquared:.3f}   adj R2={m.rsquared_adj:.3f}")
        for c in best:
            print(f"    {c:22s} beta={m.params[c]:+.4f}  t={m.tvalues[c]:+.2f}  "
                  f"p={m.pvalues[c]:.3f}")
        print("  NOTE: these three were chosen by their own p-values on this sample.")
        print("  The R2 above is an upper bound, not an out-of-sample estimate.")

print(f"\nSaved: {RESULTS_DIR / 'residual_attribution_univariate.csv'}")
