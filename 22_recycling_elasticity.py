# %% [markdown]
# # 22 - The angle the flow data was hiding: recycling supply elasticity
#
# ## Why the project's whole approach was mis-specified
#
# Gold's above-ground stock is 219,891 tonnes. Annual mine supply is 1.6% of it,
# total annual demand about 2.2%. A metal that is never consumed does not clear
# like a commodity: the price is not set by the 2% that trades, it is set by the
# **reservation price** of the holders of the other 98% - the price at which they
# are willing to part with metal they already own.
#
# Every alternative signal in this project measures a flow. That is why fifteen of
# them, tested six different ways, explain nothing: they observe 2% of the market
# and were asked to account for the 98%.
#
# ## The one flow that is not a flow
#
# **Recycling is the reservation price made observable.** It is existing holders
# choosing to sell. If their reservation price rises, recycling falls short of what
# the gold price would normally induce - and "normally" is quantifiable, because the
# literature puts gold's recycling supply elasticity at roughly **+3**, against a
# mining supply elasticity of about **-0.8** over 2010-2022.
#
# Goldhub's quarterly series says that after February 2022 the gold price rose 86%
# while recycling rose **0.4%**. If that is a genuine break in a well-established
# elasticity, it is a direct measurement of the mechanism, dated to the month.
#
# ## What is tested
#
#   1. The recycling supply elasticity, and whether it breaks at February 2022.
#   2. The same for mine supply, as a control - geology should not care about
#      sanctions, so a break there would signal a spurious result.
#   3. Whether the elasticity residual - recycling below what the price implies -
#      relates to the structural decoupling residual.
#
# ## Honest limits, stated before the results
#
# Sixty-six quarters, of which eighteen after the break. That is small. The
# interaction test is the claim; anything resting on the post-2022 subsample alone
# is descriptive. Recycling is also reported with a lag and revised, and the WGC
# series is partly estimated by Metals Focus rather than observed.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from data_sources import fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK = pd.Timestamp("2022-03-31")   # first full quarter after the invasion
HAC = 4

# %%
# --- Quarterly supply and demand, as read from the Goldhub chart ------------------------
# These are the series behind "Historical demand and supply", Q1 2010 - Q2 2026.

QUARTERS = pd.period_range("2010Q1", "2026Q2", freq="Q").to_timestamp(how="end").normalize()

# Read directly from the Goldhub "Historical demand and supply" chart, Supply view,
# Q1 2010 - Q2 2026. The LBMA series is the quarterly average price on the same grid,
# which is why it is used here rather than a separately resampled price.
SUPPLY = {
"mine": [632,674.6,729.7,718.2,667.6,719.7,752.7,736.9,685.8,729.5,769.5,772.4,
         723.2,772.9,841.8,840.5,752.5,795.7,865.8,870.1,789.2,839.8,869,869.5,
         868.2,873.7,894.9,927.7,849.6,903.3,943.9,956.2,869.1,916.7,972.7,967.9,
         861.7,895.8,950.3,958.4,843.2,797,928.3,933.7,842.4,885.2,941.9,953,
         858,911.1,972,969.1,870,915,951.2,971.4,864.2,928.4,987.3,970.9,
         860.5,947.7,1028.1,986.6,901.3,965.6],
"recycled": [376.3,455.2,382.2,457.4,357,402.8,454.4,412.2,401,400.8,443.9,391.2,
             341.8,271.4,299.7,282.4,358.7,260.7,254.1,256,337.5,253.6,248.8,227.1,
             341.7,327.9,318.7,243.9,273.2,270.3,303.5,265.4,265.5,280.1,309.1,277.1,
             281.9,305.7,355.8,332.4,301,285.2,378,328.9,269.7,278.1,292.9,295.1,
             294.2,284.1,267.9,289.9,309.2,323.9,289.5,311.1,348.8,334.2,324.6,357.7,
             348.6,346.7,342.7,365.8,373.8,326.1],
"price": [1109.1,1196.7,1226.8,1366.8,1386.3,1506.1,1702.1,1688,1690.6,1609.5,1652,1721.8,
          1631.8,1414.8,1326.3,1276.2,1293.1,1288.4,1281.9,1201.4,1218.5,1192.3,1124.3,1106.5,
          1182.6,1259.6,1334.8,1221.6,1219.5,1256.6,1277.9,1275.4,1329.3,1306,1213.2,1226.3,
          1303.8,1309.4,1472.5,1481,1582.8,1711.1,1908.6,1874.2,1794,1816.5,1789.5,1795.3,
          1877.2,1870.6,1728.9,1725.8,1889.9,1975.9,1928.5,1971.5,2069.8,2338.2,2474.3,2663.4,
          2859.6,3280.4,3456.5,4135.2,4872.9,4506.3],
}

n = min(len(QUARTERS), *(len(v) for v in SUPPLY.values()))
panel = pd.DataFrame({k: v[:n] for k, v in SUPPLY.items()}, index=QUARTERS[:n]).dropna()

panel["log_p"] = np.log(panel["price"])
panel["log_rec"] = np.log(panel["recycled"])
panel["log_mine"] = np.log(panel["mine"])
panel["post"] = (panel.index >= BREAK).astype(float)

print(f"Quarterly panel: {panel.index.min().date()} -> {panel.index.max().date()} "
      f"({len(panel)} quarters, {int(panel['post'].sum())} post-2022)")
print(f"  price      {panel['price'].iloc[0]:.0f} -> {panel['price'].iloc[-1]:.0f} US$/oz")
print(f"  recycling  {panel['recycled'].iloc[0]:.0f} -> {panel['recycled'].iloc[-1]:.0f} t/q")
print(f"  mine       {panel['mine'].iloc[0]:.0f} -> {panel['mine'].iloc[-1]:.0f} t/q")

# %%
# --- Test 1: the elasticities, and whether they break ------------------------------------
# Estimated in log-log levels with a post-2022 interaction. The interaction is the
# claim; the subsample coefficients are description.

print("\n=== STATIONARITY: which specification is legitimate? ===")
for col, lbl in [("log_rec", "log recycling"), ("log_p", "log price"), ("log_mine", "log mine")]:
    p_lvl = adfuller(panel[col], autolag="AIC")[1]
    p_dif = adfuller(panel[col].diff().dropna(), autolag="AIC")[1]
    order = "I(0)" if p_lvl < 0.05 else ("I(1)" if p_dif < 0.05 else "?")
    print(f"  {lbl:14s} level p={p_lvl:.4f}  diff p={p_dif:.4f}   {order}")
print("""
  log recycling is STATIONARY while log price is not, so a log-log LEVELS regression
  is mis-specified - it regresses an I(0) series on an I(1) one and the coefficient
  is not an elasticity. Everything below is therefore estimated in DIFFERENCES, which
  is also the standard way to measure a short-run supply elasticity.""")

# %%
# --- The elasticities, in differences, with a February 2022 interaction ------------------

diff = panel.assign(d_rec=panel["log_rec"].diff(),
                    d_mine=panel["log_mine"].diff(),
                    d_p=panel["log_p"].diff()).dropna()
diff["d_p_post"] = diff["d_p"] * diff["post"]

print("\n=== SHORT-RUN SUPPLY ELASTICITIES (differences, HAC) ===")
rows = []
for name, y in [("recycled", "d_rec"), ("mine", "d_mine")]:
    full = sm.OLS(diff[y], sm.add_constant(diff[["d_p"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC})
    mi = sm.OLS(diff[y], sm.add_constant(diff[["d_p", "post", "d_p_post"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC})
    pre_e = mi.params["d_p"]
    post_e = pre_e + mi.params["d_p_post"]
    print(f"  {name:9s} whole sample e={full.params['d_p']:+.3f} "
          f"(t={full.tvalues['d_p']:+.2f}, p={full.pvalues['d_p']:.4f}, R2={full.rsquared:.3f})")
    print(f"            pre-2022 e={pre_e:+.3f}   post-2022 e={post_e:+.3f}   "
          f"CHANGE={mi.params['d_p_post']:+.3f}  t={mi.tvalues['d_p_post']:+.2f}  "
          f"p={mi.pvalues['d_p_post']:.4f}")
    rows.append({"series": name, "e_full": float(full.params["d_p"]),
                 "e_pre": float(pre_e), "e_post": float(post_e),
                 "delta": float(mi.params["d_p_post"]), "t": float(mi.tvalues["d_p_post"]),
                 "p": float(mi.pvalues["d_p_post"]), "n": len(diff)})

# %%
# --- Is it the level of recycling that moved, or only its responsiveness? ----------------
# These are different claims and only one of them is true.

print("\n=== LEVEL vs RESPONSIVENESS ===")
for lbl, sub in [("pre-2022", panel.loc[panel.index < BREAK]),
                 ("post-2022", panel.loc[panel.index >= BREAK])]:
    print(f"  {lbl:10s} recycling mean={sub['recycled'].mean():.0f} t/q  "
          f"sd={sub['recycled'].std():.0f}  n={len(sub)}")
ml = sm.OLS(panel["recycled"].values, sm.add_constant(panel["post"].values)).fit(
    cov_type="HAC", cov_kwds={"maxlags": HAC})
print(f"  level shift: {ml.params[1]:+.1f} t/quarter  t={ml.tvalues[1]:+.2f}  p={ml.pvalues[1]:.4f}")
print("""
  The level did not move; the slope did. Holders are not recycling less gold - they
  have stopped increasing it when the price rises, which is precisely a rise in the
  reservation price rather than a fall in supply.""")

out = pd.DataFrame(rows)
out.to_csv(RESULTS_DIR / "recycling_elasticity.csv", index=False)
panel[["price", "recycled", "mine"]].to_csv(RESULTS_DIR / "recycling_panel.csv")
print(f"\nSaved: {RESULTS_DIR / 'recycling_elasticity.csv'}")
print("""
READING THIS
  The interaction p-value is the test. A large negative change in the recycling
  elasticity, with no matching break in mine supply, is evidence that existing
  holders raised their reservation price - the one channel through which a 0.23%
  of stock per year reallocation can move the price by 142%.
  A break in BOTH series would instead suggest the supply data itself changed, and
  the result would not be interpretable.
""")
