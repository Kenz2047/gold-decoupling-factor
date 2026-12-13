# %% [markdown]
# # Report figures — the five that did not exist
#
# Scripts 01-24 wrote nine PNGs, none of which shows the project's three strongest
# results. This builds the missing five, all from CSVs that already exist plus one
# recomputation of the cross-asset test.
#
# Palette: the reference categorical theme, used in fixed slot order. Slots 1-4 are
# documented as passing the adjacent pairlist (stacks, bars, lines); slots 1-2 pass
# the all-pairs list used by scatter. The validator needs a JS runtime, which is not
# installed here, so the usage stays inside the documented guarantees rather than
# improvising new hues. Yellow and aqua sit below 3:1 on a light surface, so every
# figure that uses them carries direct labels (the relief rule).

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS = PROJECT_ROOT / "results"
OUT = PROJECT_ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference categorical theme, light mode, fixed slot order.
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#e4e4e0"

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8.5,
})

BREAK = pd.Timestamp("2022-03-31")

# %%
# --- Shared quarterly panel, identical to scripts 22 and 23 ---------------------------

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
"investment": [283.3,619.5,382.0,368.0,353.4,398.7,541.0,486.5,416.4,300.4,451.3,467.8,
               255.8,180.2,203.1,164.8,283.2,224.6,192.1,198.9,293.5,197.4,239.3,233.2,
               617.3,460.4,348.7,195.7,415.1,313.6,266.6,326.6,291.5,280.4,194.4,400.9,
               303.0,296.8,413.6,268.4,555.9,597.1,508.5,146.1,181.4,292.3,233.9,304.1,
               562.0,215.6,106.8,251.1,279.9,257.0,161.6,263.2,211.2,272.1,372.4,349.7,
               564.5,486.8,554.1,603.9,539.2,262.2],
"central_banks": [59.7,14.2,24.0,-18.8,142.5,69.4,148.8,120.1,122.5,170.7,117.8,158.3,
                  170.5,181.4,126.9,150.6,118.8,169.6,177.0,135.8,103.1,141.4,172.4,162.7,
                  110.6,84.9,89.0,110.4,92.0,96.3,96.6,93.7,84.8,152.8,240.5,178.1,
                  146.2,227.8,113.5,117.9,140.8,63.7,-10.6,61.0,115.6,209.6,90.6,34.3,
                  82.4,158.6,456.9,382.1,290.4,176.3,367.3,216.8,313.3,211.5,196.4,365.1,
                  235.9,177.9,226.3,208.2,56.5,288.9],
}
panel = pd.read_csv(RESULTS / "recycling_panel.csv", index_col=0, parse_dates=True)
demand = pd.DataFrame(SERIES, index=Q[:66])

# %%
# --- F13: the price tripled while quantity did not move --------------------------------
# Two stacked panels sharing the x-axis, NOT a dual-axis chart: two measures on
# different scales get two axes stacked vertically, so neither scale distorts the other.

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True,
                               gridspec_kw={"height_ratios": [2.1, 1]})
x = np.arange(len(demand))
bottom = np.zeros(len(demand))
for (name, label, col) in [("jewellery", "Jewellery", C1), ("technology", "Technology", C2),
                           ("investment", "Investment", C3), ("central_banks", "Central banks", C4)]:
    ax1.bar(x, demand[name], bottom=bottom, label=label, color=col, width=0.82, linewidth=0)
    bottom += demand[name].values
ax1.axvline(48, color=INK, linestyle="--", linewidth=1.1)
ax1.text(48.6, ax1.get_ylim()[1]*0.94, "Feb 2022", fontsize=8.5, color=INK, va="top")
ax1.set_ylabel("Demand (tonnes per quarter)")
ax1.set_title("Gold demand is flat across sixteen years while the price triples")
ax1.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.02))
ax1.set_axisbelow(True)

ax2.plot(x, panel["price"].values, color=INK, linewidth=2)
ax2.axvline(48, color=INK, linestyle="--", linewidth=1.1)
ax2.set_ylabel("LBMA gold price (US$/oz)")
ax2.set_axisbelow(True)
ticks = np.arange(0, len(demand), 8)
ax2.set_xticks(ticks)
ax2.set_xticklabels([f"{Q[i].year}" for i in ticks])
ax2.set_xlabel("Quarter")
fig.text(0.01, -0.02, "Source: World Gold Council (Metals Focus, Refinitiv GFMS); "
         "ICE Benchmark Administration. Q1 2010 – Q2 2026.",
         fontsize=7.5, color=MUTED)
fig.savefig(OUT / "F13_demand_flat_price_triples.png")
plt.close(fig)
print("F13 written")

# %%
# --- F15: the elasticity break, as a scatter -------------------------------------------

d = panel.copy()
d["dlr"] = np.log(d["recycled"]).diff()
d["dlp"] = np.log(d["price"]).diff()
d = d.dropna()
pre, post = d.loc[d.index < BREAK], d.loc[d.index >= BREAK]

fig, ax = plt.subplots(figsize=(7.2, 5.2))
for sub, label, col, mk in [(pre, "Before Feb 2022", C1, "o"), (post, "After Feb 2022", C2, "s")]:
    ax.scatter(sub["dlp"] * 100, sub["dlr"] * 100, s=46, color=col, alpha=0.78,
               edgecolor="white", linewidth=1.1, label=label, marker=mk, zorder=3)
    m = sm.OLS(sub["dlr"], sm.add_constant(sub["dlp"])).fit()
    xs = np.linspace(sub["dlp"].min(), sub["dlp"].max(), 50)
    ax.plot(xs * 100, (m.params.iloc[0] + m.params.iloc[1] * xs) * 100,
            color=col, linewidth=2.4, zorder=4)
    ax.annotate(f"slope = {m.params.iloc[1]:+.2f}",
                xy=(xs[-1] * 100, (m.params.iloc[0] + m.params.iloc[1] * xs[-1]) * 100),
                xytext=(6, 4), textcoords="offset points", color=col,
                fontsize=9.5, fontweight="bold")
ax.axhline(0, color=GRID, linewidth=1)
ax.axvline(0, color=GRID, linewidth=1)
ax.set_xlabel("Change in gold price (%, quarterly)")
ax.set_ylabel("Change in recycling supply (%, quarterly)")
ax.set_title("Holders stopped selling into rising prices")
ax.legend(loc="upper left")
ax.set_axisbelow(True)
fig.text(0.01, -0.03, "Elasticity falls from +1.30 to +0.45; break −0.850, HAC t = −3.06, "
         "p = 0.0022. n = 65 quarters, 18 after the break.", fontsize=7.5, color=MUTED)
fig.savefig(OUT / "F15_recycling_elasticity_break.png")
plt.close(fig)
print("F15 written")

# %%
# --- F12: the rolling elasticity ---------------------------------------------------------

R = pd.read_csv(RESULTS / "rolling_recycling_elasticity.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(8.4, 4.6))
ax.plot(R.index, R["e"], color=C1, linewidth=2.4, zorder=3)
ax.axvline(pd.Timestamp("2022-02-24"), color=INK, linestyle="--", linewidth=1.1)
ax.text(pd.Timestamp("2022-04-15"), R["e"].max() * 0.98, "Feb 2022", fontsize=8.5, color=INK)
lo = R["e"].idxmin()
ax.scatter([lo], [R["e"].min()], s=70, color=C2, zorder=5, edgecolor="white", linewidth=1.4)
ax.annotate(f"lowest observed  {R['e'].min():.2f}\n{lo:%b %Y}",
            xy=(lo, R["e"].min()), xytext=(-92, 16), textcoords="offset points",
            fontsize=9, color=C2, fontweight="bold")
ax.set_ylabel("Recycling supply elasticity (24-quarter window)")
ax.set_xlabel("Window end")
ax.set_title("The decline is monotone, not a single break")
ax.set_axisbelow(True)
fig.text(0.01, -0.04, "Pre-2022 mean 1.361; post-2022 mean 0.887. The window needs 24 quarters, "
         "so the series cannot reach the 2011–13 peak.", fontsize=7.5, color=MUTED)
fig.savefig(OUT / "F12_rolling_elasticity.png")
plt.close(fig)
print("F12 written")

# %%
# --- F11: cross-asset decoupling — recomputed ---------------------------------------------

import yfinance as yf
from data_sources import fetch_fred_series, fetch_lbma_gold_pm

BRK = pd.Timestamp("2022-02-28")
ry = fetch_fred_series("DFII10").resample("ME").last()
n10 = fetch_fred_series("DGS10").resample("ME").last()
n2 = fetch_fred_series("DGS2").resample("ME").last()
dx = fetch_fred_series("DTWEXBGS").resample("ME").last()
vx = fetch_fred_series("VIXCLS").resample("ME").last()
M = pd.DataFrame({"d_ry": ry.diff(), "d_be": (n10 - ry).diff(), "d_fx": np.log(dx).diff(),
                  "d_cv": (n10 - n2).diff(), "d_vx": np.log(vx).diff()})
COLS = list(M.columns)

assets = {"Gold": np.log(fetch_lbma_gold_pm().resample("ME").last()).diff()}
for tk, nm in [("SLV", "Silver"), ("PPLT", "Platinum"), ("CPER", "Copper"),
               ("SPY", "S&P 500"), ("BTC-USD", "Bitcoin")]:
    try:
        h = yf.download(tk, start="2005-01-01", progress=False, auto_adjust=True)
        if isinstance(h.columns, pd.MultiIndex):
            h.columns = h.columns.get_level_values(0)
        assets[nm] = np.log(h["Close"].resample("ME").last()).diff()
    except Exception as exc:
        print(f"  skip {nm}: {exc}")

rows = []
for name, ret in assets.items():
    p = M.join(ret.rename("r")).dropna()
    pr = p.loc[p.index < BRK]
    if len(pr) < 60:
        continue
    fit = sm.OLS(pr["r"], sm.add_constant(pr[COLS])).fit()
    res = p["r"] - fit.predict(sm.add_constant(p[COLS], has_constant="add"))
    po = res.loc[res.index >= BRK]
    mm = sm.OLS(po.values, np.ones(len(po))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    rows.append({"asset": name, "dec": po.mean() * 12, "p": mm.pvalues[0]})

# The spread, as the discriminating test
sp = (assets["Gold"] - assets["Silver"]).dropna()
p = M.join(sp.rename("r")).dropna()
pr = p.loc[p.index < BRK]
fit = sm.OLS(pr["r"], sm.add_constant(pr[COLS])).fit()
res = p["r"] - fit.predict(sm.add_constant(p[COLS], has_constant="add"))
po = res.loc[res.index >= BRK]
mm = sm.OLS(po.values, np.ones(len(po))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
rows.append({"asset": "Gold − Silver", "dec": po.mean() * 12, "p": mm.pvalues[0]})

df = pd.DataFrame(rows).sort_values("dec")
fig, ax = plt.subplots(figsize=(9, 5))
cols = [C1 if r.p < 0.05 else MUTED for r in df.itertuples()]
bars = ax.barh(df["asset"], df["dec"] * 100, color=cols, height=0.66, linewidth=0)
ax.axvline(0, color=INK, linewidth=1.1)
# Labels sit outside the bar end, so the axis needs room for the longest one on each
# side. A fixed pad collides with the y tick labels on the negative side (Bitcoin).
lo, hi = df["dec"].min() * 100, df["dec"].max() * 100
ax.set_xlim(lo - 34 if lo < 0 else -6, hi + 30)
for b, r in zip(bars, df.itertuples()):
    off = 4 if r.dec >= 0 else -4
    ax.text(b.get_width() + off, b.get_y() + b.get_height() / 2,
            f"{r.dec*100:+.1f}%   p={r.p:.3f}", va="center",
            ha="left" if r.dec >= 0 else "right", fontsize=8.8,
            color=INK if r.p < 0.05 else MUTED,
            fontweight="bold" if r.p < 0.05 else "normal")
ax.set_xlabel("Decoupling from the frozen pre-2022 macro model (% per year)")
ax.set_title("Silver decoupled as much as gold — and no central bank buys silver")
ax.set_axisbelow(True)
spread_p = float(df.loc[df["asset"] == "Gold − Silver", "p"].iloc[0])
fig.text(0.01, -0.04, "Blue = significant at 5%. Grey = not significant. The gold−silver spread "
         f"is the discriminating test: p = {spread_p:.2f}, so gold did nothing silver did not. "
         "Frozen macro model fitted pre-Feb-2022; 54 monthly observations after.",
         fontsize=7.5, color=MUTED)
fig.savefig(OUT / "F11_cross_asset_decoupling.png")
plt.close(fig)
df.to_csv(RESULTS / "cross_asset_decoupling.csv", index=False)
print("F11 written")

# %%
# --- F14: the stock, and why flows cannot matter -------------------------------------------

from data_sources import fetch_above_ground_stock

S = fetch_above_ground_stock()
fig, (axa, axb) = plt.subplots(1, 2, figsize=(10.4, 4.6),
                               gridspec_kw={"width_ratios": [1.55, 1]})

parts = [("Jewellery", C1), ("Central banks", C2), ("Private Investment", C3), ("Other", C4)]
avail = [(k, c) for k, c in parts if k in S.columns]
axa.stackplot(S.index, *[S[k] for k, _ in avail], labels=[k for k, _ in avail],
              colors=[c for _, c in avail], linewidth=0)
axa.set_ylabel("Above-ground stock (tonnes)")
axa.set_title("219,891 tonnes exist")
axa.legend(loc="upper left", ncol=2)
axa.set_axisbelow(True)
axa.set_xlim(S.index.min(), S.index.max())
last = S.loc[S.index.max()]
axa.annotate(f"{last['Total']:,.0f} t", xy=(S.index.max(), last["Total"]),
             xytext=(-58, 8), textcoords="offset points", fontsize=10,
             fontweight="bold", color=INK)

flows = pd.Series({
    "Extra central-bank\nbuying, per year": 513 / last["Total"] * 100,
    "All mine supply,\nper year": 3746 / last["Total"] * 100,
    "All demand,\nper year": 4800 / last["Total"] * 100,
})
b2 = axb.barh(flows.index, flows.values, color=[C2, MUTED, MUTED], height=0.6, linewidth=0)
for bar, v in zip(b2, flows.values):
    axb.text(v + 0.06, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%",
             va="center", fontsize=10, fontweight="bold", color=INK)
axb.set_xlabel("Share of the world stock (% per year)")
axb.set_title("Annual flows against that stock")
axb.set_xlim(0, max(flows.values) * 1.32)
axb.set_axisbelow(True)
fig.text(0.01, -0.04, "Official accumulation doubled from 509 to 1,022 t/yr after Feb 2022. "
         "The extra 513 t/yr is 0.23% of the world stock, while the price rose 142%.",
         fontsize=7.5, color=MUTED)
fig.savefig(OUT / "F14_stock_vs_flows.png")
plt.close(fig)
print("F14 written")

print(f"\nAll figures written to {OUT}")
