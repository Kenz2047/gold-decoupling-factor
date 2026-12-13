# %% [markdown]
# # 15 - What is the post-2022 decoupling made of?
#
# Every previous test asked the alternative data to predict the gold return
# itself, and every one failed: 0 of 27 positive out-of-sample R-squareds, hit
# rates below the always-long base rate, nothing added to a HAR volatility
# forecast. That is a coherent result, but it may also be the wrong question.
#
# A monthly gold return is mostly noise plus whatever real yields, the dollar and
# momentum already explain. Asking a quarterly central-bank reserve series to
# forecast it is asking it to compete with noise on ground where it holds no
# information. The **decoupling residual** removes that handicap by construction:
#
#     D_t = r_gold_t - r_macro_hat_t
#
# is precisely the part traditional macro fails to explain, and the project's
# thesis names exactly what should be inside it - official demand,
# de-dollarisation, geopolitical risk, Asian physical demand.
#
# ## Two residuals, not one
#
# This distinction decides whether the exercise means anything.
#
#   * **D_struct** - macro coefficients estimated ONLY on data before February
#     2022, then frozen. This answers "how far has gold moved away from its
#     historical macro relationship?". A continuously re-estimated model would
#     quietly absorb the new regime and erase the very decoupling being measured.
#   * **D_oos** - expanding-window, refit each month, always predicting month t
#     from coefficients fitted strictly before it. Used wherever the question is
#     predictive, because there D_struct would leak the future.
#
# ## The trap in D_struct, and what is done about it
#
# A frozen model applied to a regime it never saw produces a residual with a large
# positive mean and possibly a trend. That IS the finding, but it also means any
# trending regressor - cumulative central-bank buying, the COFER dollar share -
# will correlate with it mechanically. This is the Granger-Newbold spurious
# regression problem in a new costume. So: the residual is tested for a unit root,
# and every result is reported both raw and demeaned within regime.
#
# ## Discipline
#
#   * **Monthly.** Forcing quarterly reserve data onto a weekly grid was a design
#     error in the earlier scripts.
#   * **Families, not 15 loose regressors.** Roughly 54 post-2022 months against
#     15 predictors is a machine for manufacturing stories.
#   * **Benjamini-Hochberg FDR** alongside raw p-values and effect sizes.
#   * Conclusions are phrased as association, not identification. This is
#     attribution, not a causal claim.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from data_sources import fetch_fred_series, fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2022-02-28")   # month-end containing the invasion
MIN_TRAIN_MONTHS = 60                     # 5 years before the first OOS residual
HAC_LAGS = 6

# %%
# --- Monthly panel ------------------------------------------------------------------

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
MACRO_COLS = list(macro.columns)
print(f"Macro panel: {panel.index.min().date()} -> {panel.index.max().date()} "
      f"({len(panel)} months)")

# %%
# --- Residual 1: structural, frozen on pre-2022 coefficients ---------------------------

pre = panel.loc[panel.index < BREAK_DATE]
frozen = sm.OLS(pre["gold_ret"], sm.add_constant(pre[MACRO_COLS])).fit()

print(f"\n=== FROZEN MACRO MODEL (fitted on {len(pre)} months before Feb-2022) ===")
print(f"R2 = {frozen.rsquared:.3f}")
for col in MACRO_COLS:
    print(f"   {col:14s} {frozen.params[col]:+.4f}  (p={frozen.pvalues[col]:.3f})")

fitted_struct = frozen.predict(sm.add_constant(panel[MACRO_COLS], has_constant="add"))
d_struct = (panel["gold_ret"] - fitted_struct).rename("d_struct")

# %%
# --- Residual 2: expanding-window, out-of-sample --------------------------------------

oos_pred, oos_dates = [], []
for i in range(MIN_TRAIN_MONTHS, len(panel)):
    train = panel.iloc[:i]
    model = sm.OLS(train["gold_ret"], sm.add_constant(train[MACRO_COLS])).fit()
    row = sm.add_constant(panel[MACRO_COLS], has_constant="add").iloc[[i]]
    oos_pred.append(float(model.predict(row).iloc[0]))
    oos_dates.append(panel.index[i])

d_oos = (panel["gold_ret"].reindex(oos_dates)
         - pd.Series(oos_pred, index=pd.DatetimeIndex(oos_dates))).rename("d_oos")

# %%
# --- Is the decoupling real, and is the residual well behaved? --------------------------

print("\n=== THE DECOUPLING ITSELF ===")
rows = []
for name, series in [("D_struct", d_struct), ("D_oos", d_oos)]:
    for period, sub in [("pre-2022", series.loc[series.index < BREAK_DATE]),
                        ("post-2022", series.loc[series.index >= BREAK_DATE])]:
        if len(sub) < 12:
            continue
        # Is the mean residual different from zero? HAC, because residuals persist.
        m = sm.OLS(sub.values, np.ones(len(sub))).fit(cov_type="HAC",
                                                      cov_kwds={"maxlags": HAC_LAGS})
        rows.append({"residual": name, "period": period, "n": len(sub),
                     "mean_monthly": float(sub.mean()),
                     "annualised": float(sub.mean() * 12),
                     "t_stat_HAC": float(m.tvalues[0]), "p_value": float(m.pvalues[0])})
decoupling = pd.DataFrame(rows)
print(decoupling.round(4).to_string(index=False))

print("\n--- Unit-root check on D_struct (a trending residual makes any regression "
      "on a trending signal spurious) ---")
for period, sub in [("pre-2022", d_struct.loc[d_struct.index < BREAK_DATE]),
                    ("post-2022", d_struct.loc[d_struct.index >= BREAK_DATE]),
                    ("full", d_struct)]:
    stat, pval = adfuller(sub.dropna(), autolag="AIC")[:2]
    verdict = "stationary" if pval < 0.05 else "CANNOT reject unit root"
    print(f"   {period:10s} ADF={stat:+.3f}  p={pval:.4f}   {verdict}")

# %%
# --- Signal families -------------------------------------------------------------------
# Four economic groups plus one single-member fiscal proxy. Grouping is not
# cosmetic: 54 post-2022 months cannot support 15 simultaneous regressors.
# cb_gold_china and cb_gold_india are excluded because the aggregate
# cb_gold_buying already contains them - the same double-count guarded against in
# script 04.

FAMILIES = {
    "official_demand": {"cb_gold_buying": +1, "cofer_usd_share_chg": -1,
                        "tic_china": -1, "tic_india": -1},
    "investment_flows": {"etf_flow_divergence": -1, "cftc_positioning": +1},
    "physical_asian": {"swiss_east_share": +1, "sge_lbma_premium": +1,
                       "india_demand_season": +1},
    "geopolitical": {"gpr": +1, "news_volume": +1, "news_sentiment": -1},
    "us_fiscal_stress": {"swap_spread": +1},
}

signals_w = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv",
                        index_col="date", parse_dates=True)
gdf_w = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv",
                    index_col="date", parse_dates=True)
signals_m = signals_w.resample("ME").last()
gdf_m = gdf_w["gdf_ew"].resample("ME").last().rename("gdf")

# Expanding median / MAD, exactly as in script 04: the statistic at month t uses
# months 0..t, all of which are known at t.
MAD_TO_SD = 1.4826
centre = signals_m.expanding(min_periods=24).median()
scale = (signals_m - centre).abs().expanding(min_periods=24).median() * MAD_TO_SD
z = ((signals_m - centre) / scale.replace(0, np.nan)).clip(-4, 4)

factors = {}
for family, members in FAMILIES.items():
    available = {c: s for c, s in members.items() if c in z.columns}
    if not available:
        continue
    signed = pd.DataFrame({c: z[c] * s for c, s in available.items()})
    # Mean over whatever is available that month, so one short series cannot
    # truncate the family.
    factors[family] = signed.mean(axis=1, skipna=True)
    print(f"  {family:18s} {len(available)} signals: {sorted(available)}")

F = pd.DataFrame(factors)
FAMILY_COLS = list(F.columns)

# %%
# --- PART A: what is the structural decoupling made of? ----------------------------------
# Contemporaneous attribution. Economic-period dating is acceptable here BECAUSE
# nothing is being forecast - this is an ex-post decomposition, and saying so is
# part of the result. Part C below switches to publication-date alignment.


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    running = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        running = min(running, p[idx] * n / (rank + 1))
        q[idx] = running
    return q


A = F.join(d_struct, how="inner").dropna()
A["post22"] = (A.index >= BREAK_DATE).astype(float)
print(f"\n=== PART A: attribution sample {A.index.min().date()} -> "
      f"{A.index.max().date()} ({len(A)} months, {int(A['post22'].sum())} post-2022) ===")

a_rows = []
for period, sub in [("pre-2022", A.loc[A["post22"] == 0]),
                    ("post-2022", A.loc[A["post22"] == 1]),
                    ("full", A)]:
    if len(sub) < 24:
        continue
    y = sub["d_struct"]
    # Demeaning within regime removes the level shift, so what remains is
    # co-movement rather than the shared drift the frozen model creates.
    for target_name, target in [("raw", y), ("demeaned", y - y.mean())]:
        model = sm.OLS(target, sm.add_constant(sub[FAMILY_COLS])).fit(
            cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
        for col in FAMILY_COLS:
            # Standardised coefficient, so families are comparable to each other.
            beta_std = model.params[col] * sub[col].std() / target.std()
            a_rows.append({"period": period, "target": target_name, "family": col,
                           "beta": float(model.params[col]),
                           "beta_std": float(beta_std),
                           "t_HAC": float(model.tvalues[col]),
                           "p_value": float(model.pvalues[col]),
                           "model_adj_r2": float(model.rsquared_adj),
                           "n": len(sub)})

part_a = pd.DataFrame(a_rows)
part_a["q_value_fdr"] = bh_fdr(part_a["p_value"].values)
part_a.to_csv(RESULTS_DIR / "decoupling_partA_attribution.csv", index=False)

print("\n--- Explanatory power of the alternative families ---")
summary = (part_a.groupby(["period", "target"])["model_adj_r2"].first()
           .unstack().round(3))
print(summary.to_string())
print("\nNOTE: adjusted R2 is compared across subsamples of very different length")
print("(pre-2022 has far more months than post-2022), so a rise is suggestive, not")
print("a test. The interaction below is the actual test.")

print("\n--- Standardised coefficients, demeaned target ---")
for period in ["pre-2022", "post-2022"]:
    block = part_a[(part_a["period"] == period) & (part_a["target"] == "demeaned")]
    if block.empty:
        continue
    print(f"\n{period} (n={block['n'].iloc[0]}):")
    for _, r in block.iterrows():
        star = "*" if r["q_value_fdr"] < 0.10 else " "
        print(f"  {star} {r['family']:18s} beta_std={r['beta_std']:+.3f}  "
              f"t={r['t_HAC']:+.2f}  p={r['p_value']:.3f}  q={r['q_value_fdr']:.3f}")

# %%
# --- PART A2: the interaction test -------------------------------------------------------
# D = a + b*X + c*Post22 + d*(X x Post22). The delta coefficient asks directly
# whether each family's association with the decoupling CHANGED after Feb-2022,
# which is the question the subsample comparison only gestures at.

inter = A.copy()
for col in FAMILY_COLS:
    inter[f"{col}_x_post"] = inter[col] * inter["post22"]

X_cols = FAMILY_COLS + ["post22"] + [f"{c}_x_post" for c in FAMILY_COLS]
inter_model = sm.OLS(inter["d_struct"], sm.add_constant(inter[X_cols])).fit(
    cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

i_rows = [{"family": col,
           "beta_pre": float(inter_model.params[col]),
           "delta_post": float(inter_model.params[f"{col}_x_post"]),
           "t_delta": float(inter_model.tvalues[f"{col}_x_post"]),
           "p_delta": float(inter_model.pvalues[f"{col}_x_post"])}
          for col in FAMILY_COLS]
part_a2 = pd.DataFrame(i_rows)
part_a2["q_delta_fdr"] = bh_fdr(part_a2["p_delta"].values)
part_a2.to_csv(RESULTS_DIR / "decoupling_partA2_interaction.csv", index=False)

print("\n=== PART A2: DID THE RELATIONSHIP CHANGE AFTER FEB-2022? ===")
print("(delta = change in slope post-2022; this is the real test)\n")
print(part_a2.round(4).to_string(index=False))
print(f"\nJoint test that ALL interactions are zero: "
      f"F={inter_model.f_test(' , '.join(f'{c}_x_post = 0' for c in FAMILY_COLS)).fvalue:.3f}")

# %%
# --- PART B: does the decoupling predict future gold returns? -----------------------------
# Mean reversion (unexplained strength gives it back) or persistence (unexplained
# strength signals a regime shift)? D_oos is used throughout: D_struct would leak
# post-2022 information into a pre-2022 forecast.

print("\n=== PART B: DOES THE DECOUPLING PREDICT RETURNS? ===")
b_rows = []
d_oos_z = ((d_oos - d_oos.expanding(min_periods=24).mean())
           / d_oos.expanding(min_periods=24).std())

for horizon in [1, 3, 6]:
    fwd = (panel["gold_ret"].shift(-1).rolling(horizon).sum()
           .shift(-(horizon - 1)).rename("fwd"))
    bframe = pd.DataFrame({"d": d_oos_z, "fwd": fwd}).dropna()
    for period, sub in [("full", bframe),
                        ("post-2022", bframe.loc[bframe.index >= BREAK_DATE])]:
        if len(sub) < 24:
            continue
        m = sm.OLS(sub["fwd"], sm.add_constant(sub["d"])).fit(
            cov_type="HAC", cov_kwds={"maxlags": max(HAC_LAGS, horizon * 2)})
        b_rows.append({"horizon_months": horizon, "period": period, "n": len(sub),
                       "n_effective": int(len(sub) / horizon),
                       "beta": float(m.params["d"]), "t_HAC": float(m.tvalues["d"]),
                       "p_value": float(m.pvalues["d"]), "r2": float(m.rsquared)})

part_b = pd.DataFrame(b_rows)
part_b["q_value_fdr"] = bh_fdr(part_b["p_value"].values)
part_b.to_csv(RESULTS_DIR / "decoupling_partB_prediction.csv", index=False)
print(part_b.round(4).to_string(index=False))
print("\nA POSITIVE beta means persistence (decoupled gold keeps rising);")
print("a NEGATIVE beta means mean reversion towards macro fair value.")
print("n_effective divides by the horizon because the windows overlap.")

# %%
# --- PART C: do the alternative signals predict the FUTURE residual? -----------------------
# The hardest test, and the one where publication timing is not optional. The
# weekly signal file was already built with release-date activation via
# asof_weekly, so resampling it to month-end inherits that alignment; the extra
# .shift(1) below guarantees no month's factor is used to predict its own month.

print("\n=== PART C: DO THE SIGNALS PREDICT NEXT MONTH'S DECOUPLING? ===")
C = F.shift(1).join(d_oos, how="inner").dropna()
C["lag_d"] = d_oos.shift(1).reindex(C.index)
C = C.dropna()

c_rows = []
for period, sub in [("full", C), ("post-2022", C.loc[C.index >= BREAK_DATE])]:
    if len(sub) < 30:
        continue
    base = sm.OLS(sub["d_oos"], sm.add_constant(sub[["lag_d"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    full = sm.OLS(sub["d_oos"], sm.add_constant(sub[["lag_d"] + FAMILY_COLS])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    c_rows.append({"period": period, "n": len(sub),
                   "adj_r2_persistence_only": float(base.rsquared_adj),
                   "adj_r2_with_signals": float(full.rsquared_adj),
                   "incremental": float(full.rsquared_adj - base.rsquared_adj),
                   "F_signals_jointly_zero": float(
                       full.f_test(" , ".join(f"{c} = 0" for c in FAMILY_COLS)).fvalue),
                   "p_joint": float(
                       full.f_test(" , ".join(f"{c} = 0" for c in FAMILY_COLS)).pvalue)})

part_c = pd.DataFrame(c_rows)
part_c.to_csv(RESULTS_DIR / "decoupling_partC_forecast.csv", index=False)
print(part_c.round(4).to_string(index=False))

print(f"\nSaved four result files to {RESULTS_DIR}")
print("""
READING THIS HONESTLY
  Part A is ex-post ASSOCIATION, not identification. The defensible phrasing is
  "these families are increasingly associated with the component of gold returns
  that traditional macro factors do not explain" - never "here is what took over".
  A null result licenses only "the public alternative variables considered here do
  not materially explain the post-2022 residual", never a claim about all data.
""")
