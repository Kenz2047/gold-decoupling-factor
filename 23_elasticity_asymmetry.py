# %% [markdown]
# # 23 - The asymmetry: buyers still respond to price, sellers stopped
#
# Script 22 found that gold's recycling supply elasticity fell from +1.30 to +0.45
# after February 2022 (change -0.850, HAC t = -3.06, p = 0.0022), while mine supply
# showed no break. That is consistent with a rise in holders' reservation price, but
# one control is not enough to establish it.
#
# ## The sharper test
#
# If the break were an artefact - of the data, of the price level, of anything
# mechanical - it should show up on **both sides of the market**. If instead it is
# reservation demand, then it is specifically the **supply** side that froze:
# existing holders stopped releasing metal into strength, while buyers went on
# reacting to price exactly as before.
#
# The World Gold Council publishes its own estimate of the jewellery demand
# elasticity at **-0.65**, which gives the demand side an external benchmark rather
# than one this project chose.
#
# So the prediction, stated before estimation:
#
#   * **Jewellery demand elasticity: no significant break.** Buyers are unchanged.
#   * **Recycling supply elasticity: significant break.** Sellers are not.
#   * The difference between the two breaks is itself significant.
#
# ## Two further checks
#
#   1. **Is 2022 unique?** A rolling elasticity over the whole sample shows whether
#      the collapse is a one-off or something that recurs - the 2011-13 gold peak is
#      inside the sample and is the obvious comparison.
#   2. **Does the mechanism connect to the outcome?** If reservation price is what
#      drives the decoupling, the rolling elasticity should relate to the structural
#      residual. If it does not, the mechanism is a description, not an explanation.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_sources import fetch_fred_series, fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK = pd.Timestamp("2022-03-31")
HAC = 4
WINDOW = 24          # quarters in the rolling elasticity window

# %%
# --- Quarterly panel, read from the Goldhub demand and supply charts --------------------

Q = pd.period_range("2010Q1", "2026Q2", freq="Q").to_timestamp(how="end").normalize()

SERIES = {
"jewellery": [564.1,432.8,560.4,531.3,610.0,539.1,510.5,473.9,560.1,497.1,551.5,553.5,
              613.2,817.3,697.4,640.5,615.3,619.9,651.2,657.5,623.5,552.3,673.0,630.6,
              484.2,456.9,516.5,565.7,551.9,551.4,541.6,622.5,532.5,538.4,589.2,637.5,
              547.5,560.6,487.3,566.9,330.7,201.1,314.3,485.8,546.4,465.1,520.1,720.8,
              518.6,498.6,586.2,605.1,535.4,501.5,584.7,586.8,538.7,416.6,546.1,523.9,
              434.6,354.2,420.0,438.9,332.1,310.3],
"technology": [115.8,116.6,119.8,114.8,112.9,114.8,111.6,98.6,103.0,99.5,97.5,90.5,
               91.6,94.6,91.3,85.1,84.8,88.1,91.2,90.9,85.3,85.3,84.4,83.0,77.8,81.5,
               84.0,85.9,80.4,83.0,85.9,90.1,83.5,85.0,87.1,86.0,81.5,82.3,83.7,85.1,
               74.1,70.3,78.8,85.8,82.7,81.6,85.2,87.7,82.6,79.5,78.8,73.9,72.8,72.8,
               77.3,82.2,80.2,80.2,82.9,82.8,80.4,78.6,81.7,82.1,81.6,80.4],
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

n = min(len(Q), *(len(v) for v in SERIES.values()))
p = pd.DataFrame({k: v[:n] for k, v in SERIES.items()}, index=Q[:n])
for c in ["jewellery", "technology", "recycled", "price"]:
    p["d_" + c] = np.log(p[c]).diff()
p["post"] = (p.index >= BREAK).astype(float)
d = p.dropna().copy()
d["dp_post"] = d["d_price"] * d["post"]

print(f"Panel: {d.index.min().date()} -> {d.index.max().date()} "
      f"({len(d)} quarters, {int(d['post'].sum())} post-2022)")

# %%
# --- The asymmetry test -----------------------------------------------------------------

print("\n=== ELASTICITIES AND THEIR BREAKS (differences, HAC) ===")
print("external benchmarks: WGC puts jewellery demand elasticity at -0.65\n")
rows = []
for name, col in [("recycled (SUPPLY)", "d_recycled"),
                  ("jewellery (DEMAND)", "d_jewellery"),
                  ("technology (DEMAND)", "d_technology")]:
    full = sm.OLS(d[col], sm.add_constant(d[["d_price"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC})
    mi = sm.OLS(d[col], sm.add_constant(d[["d_price", "post", "dp_post"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC})
    pre_e, delta = mi.params["d_price"], mi.params["dp_post"]
    print(f"  {name:20s} whole e={full.params['d_price']:+.3f} "
          f"(t={full.tvalues['d_price']:+.2f}, p={full.pvalues['d_price']:.4f})")
    print(f"  {'':20s} pre={pre_e:+.3f}  post={pre_e+delta:+.3f}  "
          f"BREAK={delta:+.3f}  t={mi.tvalues['dp_post']:+.2f}  p={mi.pvalues['dp_post']:.4f}")
    rows.append({"series": name, "e_full": float(full.params["d_price"]),
                 "e_pre": float(pre_e), "e_post": float(pre_e + delta),
                 "break": float(delta), "t": float(mi.tvalues["dp_post"]),
                 "p": float(mi.pvalues["dp_post"])})

# %%
# --- Is the supply break significantly different from the demand break? ------------------
# Stacking both sides in one regression lets the difference be tested directly rather
# than eyeballed from two separate p-values.

stack = pd.concat([
    d[["d_price", "post", "dp_post"]].assign(y=d["d_recycled"], supply=1.0),
    d[["d_price", "post", "dp_post"]].assign(y=d["d_jewellery"], supply=0.0),
])
stack["dp_sup"] = stack["d_price"] * stack["supply"]
stack["post_sup"] = stack["post"] * stack["supply"]
stack["dp_post_sup"] = stack["dp_post"] * stack["supply"]

joint = sm.OLS(stack["y"], sm.add_constant(
    stack[["d_price", "post", "dp_post", "supply", "dp_sup", "post_sup", "dp_post_sup"]])).fit(
    cov_type="HAC", cov_kwds={"maxlags": HAC})
print("\n=== IS THE SUPPLY-SIDE BREAK DIFFERENT FROM THE DEMAND-SIDE BREAK? ===")
print(f"  triple interaction (price x post x supply) = {joint.params['dp_post_sup']:+.3f}  "
      f"t={joint.tvalues['dp_post_sup']:+.2f}  p={joint.pvalues['dp_post_sup']:.4f}")
print("  A significant negative value means the freeze is specific to the SELL side.")

# %%
# --- Is 2022 unique, or does the elasticity collapse periodically? ----------------------

print(f"\n=== ROLLING RECYCLING ELASTICITY ({WINDOW}-quarter window) ===")
roll = []
for i in range(WINDOW, len(d) + 1):
    w = d.iloc[i - WINDOW:i]
    m = sm.OLS(w["d_recycled"], sm.add_constant(w[["d_price"]])).fit()
    roll.append({"date": w.index[-1], "e": float(m.params["d_price"]),
                 "t": float(m.tvalues["d_price"])})
R = pd.DataFrame(roll).set_index("date")
print(R.groupby(R.index.year)["e"].mean().round(3).to_string())
lo = R["e"].idxmin()
print(f"\n  minimum elasticity {R['e'].min():+.3f} in window ending {lo.date()}")
print(f"  2012-2014 mean: {R.loc['2012':'2014','e'].mean():+.3f}" if len(R.loc['2012':'2014']) else "")
print(f"  post-2022 mean: {R.loc[R.index >= BREAK, 'e'].mean():+.3f}   "
      f"pre-2022 mean: {R.loc[R.index < BREAK, 'e'].mean():+.3f}")

# %%
# --- Does the mechanism connect to the decoupling residual? ------------------------------

ry = fetch_fred_series("DFII10").resample("QE").last()
n10 = fetch_fred_series("DGS10").resample("QE").last()
n2 = fetch_fred_series("DGS2").resample("QE").last()
dx = fetch_fred_series("DTWEXBGS").resample("QE").last()
vx = fetch_fred_series("VIXCLS").resample("QE").last()
M = pd.DataFrame({"d_ry": ry.diff(), "d_be": (n10 - ry).diff(), "d_fx": np.log(dx).diff(),
                  "d_cv": (n10 - n2).diff(), "d_vx": np.log(vx).diff()})
gq = np.log(fetch_lbma_gold_pm().resample("QE").last()).diff()
mp = M.join(gq.rename("r")).dropna()
pre_m = mp.loc[mp.index < BREAK]
fz = sm.OLS(pre_m["r"], sm.add_constant(pre_m[list(M.columns)])).fit()
resid = mp["r"] - fz.predict(sm.add_constant(mp[list(M.columns)], has_constant="add"))

link = pd.DataFrame({"resid": resid, "elasticity": R["e"]}).dropna()
if len(link) > 20:
    m = sm.OLS(link["resid"], sm.add_constant(link[["elasticity"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC})
    print("\n=== DOES THE ROLLING ELASTICITY EXPLAIN THE DECOUPLING RESIDUAL? ===")
    print(f"  n={len(link)}  beta={m.params['elasticity']:+.4f}  t={m.tvalues['elasticity']:+.2f}  "
          f"p={m.pvalues['elasticity']:.4f}  R2={m.rsquared:.3f}")
    print("  A NEGATIVE beta is the prediction: lower selling-side elasticity (holders")
    print("  less willing to sell) goes with a larger unexplained gold return.")

pd.DataFrame(rows).to_csv(RESULTS_DIR / "elasticity_asymmetry.csv", index=False)
R.to_csv(RESULTS_DIR / "rolling_recycling_elasticity.csv")
print(f"\nSaved to {RESULTS_DIR}")
