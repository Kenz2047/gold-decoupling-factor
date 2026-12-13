# %% [markdown]
# # 16 - The decoupling as a level shift, tested against stocks not flows
#
# Script 15 found the decoupling to be real and large - gold ran 12.5% a year
# above a macro model frozen on pre-2022 coefficients - but found no alternative
# family explaining its month-to-month variation, before or after 2022.
#
# That pattern has an obvious reading, and it points at a design error running
# through the whole project. A level shift has almost no monthly variation to
# explain. Every signal in `03_gdf_signals.py` is a CHANGE by construction:
# central-bank holdings enter as a 12-month percentage change, the COFER dollar
# share as a 4-quarter difference, Treasury holdings as a 12-month change. Those
# choices are defensible for a flow signal, but they are the wrong functional form
# for the economics being claimed.
#
# Sustained official accumulation is a **stock** phenomenon. A central bank that
# permanently holds more gold does not push the price up once and stop - it
# removes supply from the float for good, which shows up as a persistently higher
# price level relative to macro fundamentals. Differencing that away and then
# asking why the residual is unexplained is asking the data a question its own
# preprocessing has already made unanswerable.
#
# ## What is tested here
#
#   1. **Cointegration.** The CUMULATIVE decoupling C_t = sum of D_struct is the
#      total unexplained log gain. If official accumulation is what holds gold
#      above its macro fair value, C_t and the level of official holdings should
#      share a long-run relationship. Both are non-stationary, so a plain
#      regression between them would be exactly the spurious regression
#      Granger-Newbold warn about - hence Engle-Granger and Johansen, not OLS.
#   2. **Level-shift absorption.** How much of the post-2022 dummy in D_struct
#      survives once official accumulation is allowed to explain it? A dummy is
#      only a label for ignorance; a variable that absorbs it is an explanation.
#
# ## What this cannot show
#
# Cointegration is co-movement with a long-run anchor, not causation. Official
# buying and gold's departure from macro fundamentals may both respond to a third
# force - the same sanctions risk that motivated the reserve shift in the first
# place. Nothing here separates those.

# %%
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from data_sources import fetch_fred_series, fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2022-02-28")
HAC_LAGS = 6

IMF_IRFCL_URL = "https://api.imf.org/external/sdmx/2.1/data/IRFCL"
IMF_GOLD_INDICATOR = "IRFCLDT1_IRFCL56V_FTO"
IMF_SECTOR = "S1XS1311"
IMF_GOLD_COUNTRIES = ["CHN", "IND", "TUR", "POL", "SGP", "QAT", "KAZ", "CZE"]
COFER_KEY = "G001.AFXRA.CI_USD.SHRO_PT.Q"   # world, allocated FX reserves, USD share %

# %%
# --- Levels, deliberately re-fetched ---------------------------------------------------
# Script 03 returns changes by design, so the levels have to be rebuilt here. The
# duplication is intentional and small: 03's contract is "signals", and this
# script's whole point is that the differencing there was the wrong choice.


def imf_series(url: str, key: str, start: str = "1999") -> pd.Series | None:
    try:
        resp = requests.get(f"{url}/{key}", params={"startPeriod": start}, timeout=90)
        resp.raise_for_status()
    except Exception:
        return None
    pairs = re.findall(r'TIME_PERIOD="([^"]+)" OBS_VALUE="([^"]+)"', resp.text)
    if not pairs:
        return None
    values = {}
    for period, value in pairs:
        try:
            stamp = pd.Period(period.replace("-M", "-"),
                              freq="Q" if "Q" in period else "M").to_timestamp(how="end").normalize()
            values[stamp] = float(value)
        except Exception:
            continue
    return pd.Series(values).sort_index() if values else None


print("Fetching official gold holdings (levels)...")
holdings = {}
for code in IMF_GOLD_COUNTRIES:
    s = imf_series(IMF_IRFCL_URL, f"{code}.{IMF_GOLD_INDICATOR}.{IMF_SECTOR}.M")
    if s is not None:
        holdings[code] = s
frame = pd.DataFrame(holdings).sort_index().resample("ME").last()
print(f"  countries: {list(frame.columns)}")

# CHAIN-LINKED LEVEL INDEX. Countries enter the IMF panel at different dates, so a
# naive sum jumps when a new reporter appears. Comparing only the countries that
# report at both t-1 and t, then compounding the ratios, gives a level index whose
# growth is always like-for-like - the same logic script 03 applies to the
# 12-month growth rate, carried to a level.
ratios = {}
for i in range(1, len(frame)):
    now, then = frame.iloc[i], frame.iloc[i - 1]
    both = now.notna() & then.notna()
    if both.sum() == 0 or then[both].sum() == 0:
        continue
    ratios[frame.index[i]] = now[both].sum() / then[both].sum()
cb_level = (pd.Series(ratios).sort_index().cumprod() * 100.0).rename("cb_gold_level")

print("Fetching COFER dollar share (level)...")
cofer_level = imf_series("https://api.imf.org/external/sdmx/2.1/data/COFER",
                         COFER_KEY).rename("cofer_usd_share")
cofer_level = cofer_level.resample("ME").last().ffill(limit=3)
print(f"  COFER {cofer_level.dropna().iloc[0]:.1f}% -> {cofer_level.dropna().iloc[-1]:.1f}%")

# %%
# --- Rebuild the structural residual exactly as in script 15 ---------------------------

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

pre = panel.loc[panel.index < BREAK_DATE]
frozen = sm.OLS(pre["gold_ret"], sm.add_constant(pre[MACRO_COLS])).fit()
d_struct = (panel["gold_ret"]
            - frozen.predict(sm.add_constant(panel[MACRO_COLS], has_constant="add"))
            ).rename("d_struct")

# The cumulative decoupling: total log gain gold has delivered beyond what its
# pre-2022 macro relationship predicts.
c_decoupling = d_struct.cumsum().rename("cum_decoupling")

# %%
# --- Test 1: are these series non-stationary, and do they cointegrate? -------------------

levels = pd.DataFrame({
    "cum_decoupling": c_decoupling,
    "cb_gold_level": np.log(cb_level),
    "cofer_usd_share": cofer_level,
}).dropna()

print(f"\nLevel panel: {levels.index.min().date()} -> {levels.index.max().date()} "
      f"({len(levels)} months)")

print("\n=== ADF UNIT-ROOT TESTS ON LEVELS ===")
print("(cointegration is only meaningful if each series is individually I(1))")
adf_rows = []
for col in levels.columns:
    lvl_p = adfuller(levels[col], autolag="AIC")[1]
    dif_p = adfuller(levels[col].diff().dropna(), autolag="AIC")[1]
    adf_rows.append({"series": col, "p_level": lvl_p, "p_first_diff": dif_p,
                     "verdict": "I(1)" if lvl_p > 0.05 and dif_p < 0.05 else "not I(1)"})
adf = pd.DataFrame(adf_rows)
print(adf.round(4).to_string(index=False))

print("\n=== ENGLE-GRANGER COINTEGRATION with the cumulative decoupling ===")
coint_rows = []
for col in ["cb_gold_level", "cofer_usd_share"]:
    stat, pval, _ = coint(levels["cum_decoupling"], levels[col])
    coint_rows.append({"pair": f"cum_decoupling ~ {col}", "eg_stat": stat, "p_value": pval,
                       "verdict": "COINTEGRATED" if pval < 0.05 else "no cointegration"})
eg = pd.DataFrame(coint_rows)
print(eg.round(4).to_string(index=False))

print("\n=== JOHANSEN (all three jointly) ===")
joh = coint_johansen(levels.values, det_order=0, k_ar_diff=2)
for i, (trace, crit) in enumerate(zip(joh.lr1, joh.cvt[:, 1])):
    print(f"   r <= {i}:  trace={trace:7.3f}   5% critical={crit:7.3f}   "
          f"{'REJECT (cointegration)' if trace > crit else 'cannot reject'}")

# %%
# --- Test 2: does official accumulation absorb the post-2022 level shift? -----------------
# A dummy measures the shift; it does not explain it. The question is how much of
# it survives once the level of official holdings is allowed to compete.

shift = pd.DataFrame({"d": d_struct}).join(
    pd.DataFrame({"cb_level": np.log(cb_level), "cofer": cofer_level})).dropna()
shift["post22"] = (shift.index >= BREAK_DATE).astype(float)

dummy_only = sm.OLS(shift["d"], sm.add_constant(shift[["post22"]])).fit(
    cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
with_levels = sm.OLS(shift["d"], sm.add_constant(shift[["post22", "cb_level", "cofer"]])).fit(
    cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
levels_only = sm.OLS(shift["d"], sm.add_constant(shift[["cb_level", "cofer"]])).fit(
    cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

print("\n=== DOES OFFICIAL ACCUMULATION ABSORB THE POST-2022 SHIFT? ===")
print(f"\n  Dummy alone            post22 = {dummy_only.params['post22']*12:+.2%}/yr  "
      f"(t={dummy_only.tvalues['post22']:+.2f}, p={dummy_only.pvalues['post22']:.3f})")
print(f"  Adding official levels post22 = {with_levels.params['post22']*12:+.2%}/yr  "
      f"(t={with_levels.tvalues['post22']:+.2f}, p={with_levels.pvalues['post22']:.3f})")
absorbed = 1 - with_levels.params["post22"] / dummy_only.params["post22"]
print(f"\n  Share of the shift absorbed: {absorbed:.1%}")
print(f"  Levels alone, no dummy: R2 = {levels_only.rsquared:.3f}   "
      f"cb_level t={levels_only.tvalues['cb_level']:+.2f}, "
      f"cofer t={levels_only.tvalues['cofer']:+.2f}")

summary = pd.DataFrame([
    {"spec": "dummy_only", "post22_annual": dummy_only.params["post22"] * 12,
     "post22_t": dummy_only.tvalues["post22"], "post22_p": dummy_only.pvalues["post22"],
     "r2": dummy_only.rsquared},
    {"spec": "dummy_plus_official_levels", "post22_annual": with_levels.params["post22"] * 12,
     "post22_t": with_levels.tvalues["post22"], "post22_p": with_levels.pvalues["post22"],
     "r2": with_levels.rsquared},
    {"spec": "official_levels_only", "post22_annual": np.nan, "post22_t": np.nan,
     "post22_p": np.nan, "r2": levels_only.rsquared},
])
summary.to_csv(RESULTS_DIR / "decoupling_levels_shift.csv", index=False)
adf.to_csv(RESULTS_DIR / "decoupling_levels_adf.csv", index=False)
eg.to_csv(RESULTS_DIR / "decoupling_levels_cointegration.csv", index=False)

print(f"\nSaved three result files to {RESULTS_DIR}")
print("""
READING THIS HONESTLY
  Cointegration would establish a shared long-run anchor, not causation: official
  buying and gold's departure from macro fundamentals plausibly both respond to
  the same sanctions risk. And absorption of a dummy by a trending regressor is
  weak evidence on its own - any series rising through 2022 will absorb some of
  it, which is why the cointegration test comes first.
""")
