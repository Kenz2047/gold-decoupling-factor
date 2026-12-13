# %% [markdown]
# # 18 - Separating what is gold-specific from what is monetary
#
# Script 17 established two things. The decoupling is larger and far more
# significant than previously measured once gold's own momentum is removed from
# the macro benchmark (+20.5%/yr, t=3.35, p=0.0008). And it is **not specific to
# gold**: silver decoupled by at least as much, and the gold-minus-silver spread
# shows no decoupling at all (-7.9%/yr, t=-0.82, p=0.41).
#
# That matters because no central bank buys silver. Silver has no reserve role and
# appears in neither COFER nor IRFCL nor TIC. A mechanism that acts only on gold
# cannot be the primary driver of a move gold shares equally with silver.
#
# It also explains, at last, why every alternative signal in this project failed:
# each one measures a gold-only mechanism, and the dominant phenomenon is not
# gold-only. The instruments were fine; they were pointed at the wrong compartment.
#
# ## Gold remains the subject
#
# Silver is a control, not a new topic. It is used here to split gold's move into
# two parts that can be tested separately:
#
#   * **The shared component** - what gold and silver did together. If this is
#     monetary-hedge demand (debasement, sovereign stress, long-run inflation),
#     then variables measuring that should explain gold's residual AND silver's.
#   * **The gold-specific component** - the gold-minus-silver spread residual.
#     This is the ONLY place official reserve demand can show up, and it is the
#     fairest test the existing signals have been given. If central-bank buying
#     had a real gold-only effect, however secondary, this is where it lives.
#
# Part 2 is the important one for the project's own thesis, and it is constructed
# to give that thesis its best available chance rather than its worst.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf

from data_sources import fetch_fred_series, fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2022-02-28")
HAC_LAGS = 6

# %%
# --- Frozen macro benchmark, pure macro (no gold price variables) -----------------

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
MACRO_COLS = list(MACRO.columns)

gold_ret = np.log(fetch_lbma_gold_pm().resample("ME").last()).diff()
slv = yf.download("SLV", start="2005-01-01", progress=False, auto_adjust=True)
if isinstance(slv.columns, pd.MultiIndex):
    slv.columns = slv.columns.get_level_values(0)
silver_ret = np.log(slv["Close"].resample("ME").last()).diff()


def frozen_residual(ret: pd.Series, label: str) -> pd.Series:
    """Residual against a macro model fitted only on months before Feb-2022."""
    p = MACRO.join(ret.rename("r")).dropna()
    pre = p.loc[p.index < BREAK_DATE]
    fit = sm.OLS(pre["r"], sm.add_constant(pre[MACRO_COLS])).fit()
    resid = p["r"] - fit.predict(sm.add_constant(p[MACRO_COLS], has_constant="add"))
    post = resid.loc[resid.index >= BREAK_DATE]
    m = sm.OLS(post.values, np.ones(len(post))).fit(cov_type="HAC",
                                                    cov_kwds={"maxlags": HAC_LAGS})
    print(f"  {label:26s} pre-2022 R2={fit.rsquared:.3f}   "
          f"decoupling={post.mean()*12:+.2%}/yr (t={m.tvalues[0]:+.2f}, p={m.pvalues[0]:.4f})")
    return resid.rename(label)


print("=== THE THREE RESIDUALS ===")
r_gold = frozen_residual(gold_ret, "gold")
r_silver = frozen_residual(silver_ret, "silver")
r_spread = frozen_residual((gold_ret - silver_ret).dropna(), "gold_minus_silver")

# %%
# --- Monetary-hedge variables ------------------------------------------------------
# What gold shares with silver but not with copper is private monetary-hedge
# demand: debasement fear, sovereign credit stress, long-horizon inflation. These
# are the public series that measure it. Levels are used where the hypothesis is
# about a standing condition, changes where it is about news.

print("\nFetching monetary-hedge series...")
MON_SPECS = {
    "infl_5y5y": ("T5YIFR", "level"),          # 5y5y forward inflation expectation
    "credit_stress": ("BAMLH0A0HYM2", "level"),  # high-yield option-adjusted spread
    "fed_balance": ("WALCL", "yoy"),           # Fed balance sheet, 12m growth
    "money_m2": ("M2SL", "yoy"),               # broad money, 12m growth
    "fed_debt": ("GFDEBTN", "yoy"),            # federal debt outstanding, 12m growth
    "term_spread_30_10": ("DGS30", "level"),   # long-end duration/fiscal premium
}
monetary = {}
for name, (series_id, transform) in MON_SPECS.items():
    try:
        raw = fetch_fred_series(series_id).resample("ME").last()
        monetary[name] = raw if transform == "level" else raw.pct_change(12) * 100.0
        print(f"  {name:20s} {series_id:14s} ok")
    except Exception as exc:
        print(f"  {name:20s} {series_id:14s} FAILED: {exc}")

MON = pd.DataFrame(monetary)
# The gold/silver ratio is itself a classic monetary-stress gauge and costs nothing.
MON["gold_silver_ratio"] = (np.log(fetch_lbma_gold_pm().resample("ME").last())
                            - np.log(slv["Close"].resample("ME").last()))

MON_Z = MON.copy()
centre = MON_Z.expanding(min_periods=24).median()
scale = (MON_Z - centre).abs().expanding(min_periods=24).median() * 1.4826
MON_Z = ((MON_Z - centre) / scale.replace(0, np.nan)).clip(-4, 4)

# %%
# --- Gold-specific signals, on economic-period dating -------------------------------

RELEASE_LAG_DAYS = {
    "cofer_usd_share_chg": 100, "tic_china": 45, "tic_india": 45,
    "cb_gold_buying": 30, "cb_gold_china": 30, "cb_gold_india": 30,
    "swiss_east_share": 25, "cftc_positioning": 3,
    "swap_spread": 1, "sge_lbma_premium": 1, "etf_flow_divergence": 1,
}
SIGNS = {"gpr": +1, "etf_flow_divergence": -1, "swap_spread": +1,
         "cftc_positioning": +1, "cb_gold_buying": +1, "cb_gold_china": +1,
         "cb_gold_india": +1, "tic_china": -1, "tic_india": -1,
         "cofer_usd_share_chg": -1, "news_volume": +1, "news_sentiment": -1,
         "swiss_east_share": +1, "sge_lbma_premium": +1, "india_demand_season": +1,
         "gdf_ew": +1}

signals_w = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv",
                        index_col="date", parse_dates=True)
gdf_w = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)

undone = {}
for col in signals_w.columns:
    s = signals_w[col].copy()
    lag = RELEASE_LAG_DAYS.get(col, 0)
    if lag:
        s.index = s.index - pd.Timedelta(days=lag)
    undone[col] = s.resample("ME").last()
undone["gdf_ew"] = gdf_w["gdf_ew"].resample("ME").last()
SIG = pd.DataFrame(undone)

centre = SIG.expanding(min_periods=24).median()
scale = (SIG - centre).abs().expanding(min_periods=24).median() * 1.4826
SIG_Z = ((SIG - centre) / scale.replace(0, np.nan)).clip(-4, 4)
SIG_Z = SIG_Z.apply(lambda c: c * SIGNS.get(c.name, +1))

# The signals that are gold-only by construction: no central bank, refiner or
# reserve manager deals in silver through these channels.
GOLD_ONLY = ["cb_gold_buying", "cb_gold_china", "cb_gold_india", "cofer_usd_share_chg",
             "tic_china", "tic_india", "swiss_east_share", "sge_lbma_premium",
             "etf_flow_divergence", "gdf_ew"]
GOLD_ONLY = [c for c in GOLD_ONLY if c in SIG_Z.columns]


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


def screen(targets: dict[str, pd.Series], predictors: pd.DataFrame,
           label: str) -> pd.DataFrame:
    """Univariate HAC regressions on non-overlapping monthly data, FDR-controlled.

    Monthly and non-overlapping throughout: script 17's only apparent successes
    were artefacts of 3-month rolling windows, which survived leave-one-out but
    vanished the moment the windows stopped overlapping.
    """
    rows = []
    for tname, target in targets.items():
        for period in ["pre-2022", "post-2022"]:
            mask = ((target.index < BREAK_DATE) if period == "pre-2022"
                    else (target.index >= BREAK_DATE))
            for col in predictors.columns:
                df = pd.DataFrame({"y": target[mask],
                                   "x": predictors[col].reindex(target.index)[mask]}).dropna()
                if len(df) < 24 or df["x"].std() == 0:
                    continue
                m = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(
                    cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
                rows.append({"block": label, "target": tname, "period": period,
                             "signal": col, "n": len(df),
                             "beta_std": float(m.params["x"] * df["x"].std() / df["y"].std()),
                             "t_HAC": float(m.tvalues["x"]),
                             "p_value": float(m.pvalues["x"]), "r2": float(m.rsquared)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_fdr"] = (out.groupby(["target", "period"])["p_value"]
                        .transform(lambda s: bh_fdr(s.values)))
    return out


# %%
# --- PART 1: does monetary-hedge demand explain the SHARED move? ---------------------

print("\n=== PART 1: MONETARY-HEDGE VARIABLES vs GOLD (silver as control) ===")
part1 = screen({"gold": r_gold, "silver": r_silver}, MON_Z, "monetary")
part1.to_csv(RESULTS_DIR / "gold_specific_part1_monetary.csv", index=False)

surv1 = part1[(part1["q_fdr"] < 0.10) & (part1["period"] == "post-2022")]
if surv1.empty:
    print("  Nothing survives FDR post-2022 for either metal.")
else:
    print(surv1[["target", "signal", "n", "beta_std", "t_HAC", "p_value", "q_fdr", "r2"]]
          .round(4).to_string(index=False))
    print("\n  A variable significant for BOTH metals is the shared monetary channel.")
    print("  One significant for gold only would be gold-specific after all.")

# %%
# --- PART 2: the fairest test the project's own signals have had ----------------------
# The gold-minus-silver residual is the purely gold-specific component of gold's
# move. Official reserve demand can only act here. If central-bank buying matters
# at all, however secondary, this is where it must appear.

print("\n=== PART 2: GOLD-ONLY SIGNALS vs THE GOLD-SPECIFIC RESIDUAL ===")
print(f"    (target = gold minus silver, macro-adjusted; signals = {len(GOLD_ONLY)})")
part2 = screen({"gold_minus_silver": r_spread, "gold": r_gold}, SIG_Z[GOLD_ONLY], "gold_only")
part2.to_csv(RESULTS_DIR / "gold_specific_part2_official.csv", index=False)

for period in ["pre-2022", "post-2022"]:
    block = part2[(part2["target"] == "gold_minus_silver") & (part2["period"] == period)]
    if block.empty:
        continue
    print(f"\n  --- {period} (n={block['n'].max()}) ---")
    print(block.sort_values("p_value")[["signal", "beta_std", "t_HAC", "p_value", "q_fdr", "r2"]]
          .round(4).to_string(index=False))

surv2 = part2[(part2["q_fdr"] < 0.10) & (part2["target"] == "gold_minus_silver")]
print("\n  SURVIVING FDR:", "none" if surv2.empty else
      ", ".join(f"{r.signal} ({r.period}, q={r.q_fdr:.3f})" for r in surv2.itertuples()))

# %%
# --- Joint model on the gold-specific residual, post-2022 -----------------------------

spread_post = pd.DataFrame({"y": r_spread}).join(SIG_Z[GOLD_ONLY]).dropna()
spread_post = spread_post.loc[spread_post.index >= BREAK_DATE]
usable = [c for c in GOLD_ONLY if c in spread_post.columns and spread_post[c].std() > 0]
if len(spread_post) > len(usable) + 10:
    m = sm.OLS(spread_post["y"], sm.add_constant(spread_post[usable])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    f = m.f_test(" , ".join(f"{c} = 0" for c in usable))
    print(f"\n=== JOINT TEST, gold-specific residual post-2022 (n={len(spread_post)}) ===")
    print(f"  R2={m.rsquared:.3f}  adj R2={m.rsquared_adj:.3f}  "
          f"F(all signals = 0)={float(f.fvalue):.3f}  p={float(f.pvalue):.4f}")

print(f"\nSaved two result files to {RESULTS_DIR}")
print("""
HOW TO READ THIS
  Part 2 is the decisive one for the project's stated thesis. The gold-minus-silver
  residual isolates everything gold did that silver did not, which is the only
  channel through which official reserve demand can operate. A null here does not
  prove central banks were irrelevant - the spread test has low power on 54 months
  - but it does mean the project cannot claim to have measured their effect.
""")
