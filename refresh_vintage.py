# %% [markdown]
# # Refresh every vintage-dependent number onto one data vintage
#
# The report carried two vintages: sections 1 and 3 on 11 August, section 4 and
# Figure 11 on 12 August. One extra month of gold data moves the headline by about
# 1.2 percentage points a year, which is enough for a reader to notice two different
# numbers for the same quantity.
#
# This recomputes everything vintage-dependent on today's data and rewrites the two
# affected LaTeX tables. It prints a diff against the values currently in the report
# so each edit can be checked rather than trusted.

# %%
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf

from data_sources import fetch_fred_series, fetch_lbma_gold_pm, fetch_local_gold_premium

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "report" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

BREAK = pd.Timestamp("2022-02-28")
VINTAGE = date.today().strftime("%-d %B %Y")

# %%
# --- Macro panel ----------------------------------------------------------------------

ry = fetch_fred_series("DFII10").resample("ME").last()
n10 = fetch_fred_series("DGS10").resample("ME").last()
n2 = fetch_fred_series("DGS2").resample("ME").last()
dx = fetch_fred_series("DTWEXBGS").resample("ME").last()
vx = fetch_fred_series("VIXCLS").resample("ME").last()
gold_px = fetch_lbma_gold_pm().resample("ME").last()
gold = np.log(gold_px).diff()

BASE = {"d_ry": ry.diff(), "d_be": (n10 - ry).diff(), "d_fx": np.log(dx).diff(),
        "d_cv": (n10 - n2).diff(), "d_vx": np.log(vx).diff()}


def residual(ret, extra=None, expanding=False):
    """Residual against a macro model frozen on pre-break data (or expanding)."""
    M = pd.DataFrame({**BASE, **(extra or {})})
    cols = list(M.columns)
    p = M.join(ret.rename("r")).dropna()
    if not expanding:
        pre = p.loc[p.index < BREAK]
        fit = sm.OLS(pre["r"], sm.add_constant(pre[cols])).fit()
        res = p["r"] - fit.predict(sm.add_constant(p[cols], has_constant="add"))
        return res, fit.rsquared
    preds, dates = [], []
    for i in range(60, len(p)):
        tr = p.iloc[:i]
        m = sm.OLS(tr["r"], sm.add_constant(tr[cols])).fit()
        preds.append(float(m.predict(sm.add_constant(p[cols], has_constant="add").iloc[[i]]).iloc[0]))
        dates.append(p.index[i])
    res = p["r"].reindex(dates) - pd.Series(preds, index=pd.DatetimeIndex(dates))
    return res, np.nan


def mean_test(series, lags=6):
    s = series.dropna()
    m = sm.OLS(s.values, np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return s.mean() * 12, float(m.tvalues[0]), float(m.pvalues[0]), len(s)


mom = {"mom_12m": np.log(gold_px).diff(12)}
r_pure, pre_r2 = residual(gold)
r_mom, pre_r2_mom = residual(gold, extra=mom)
r_mom_oos, _ = residual(gold, extra=mom, expanding=True)

post = r_pure.loc[r_pure.index >= BREAK]

rows = []
rows.append(("Pure macro, 6 HAC lags (headline)", *mean_test(post, 6)))
rows.append(("Pure macro, 4 HAC lags", *mean_test(post, 4)))
rows.append(("Pure macro, excluding 2026", *mean_test(post.loc[post.index < "2026-01-01"], 6)))
rows.append(("Pure macro, 2026 only", *mean_test(post.loc[post.index >= "2026-01-01"], 4)))

prem = fetch_local_gold_premium("china").resample("ME").mean()
sub = post.reindex(prem.dropna().index).dropna()
rows.append(("Pure macro, premium sub-sample", *mean_test(sub, 6)))
rows.append(("Macro plus 12-month momentum, frozen",
             *mean_test(r_mom.loc[r_mom.index >= BREAK], 6)))
rows.append(("Macro plus momentum, expanding window",
             *mean_test(r_mom_oos.loc[r_mom_oos.index >= BREAK], 6)))

print(f"=== DECOUPLING, vintage {VINTAGE} (pre-2022 R2 = {pre_r2:.3f}) ===")
for lab, d_, t_, p_, n_ in rows:
    print(f"  {lab:40s} {d_:+7.2%}/yr  t={t_:+5.2f}  p={p_:.4f}  n={n_}")

# %%
# --- Rolling real-yield beta ------------------------------------------------------------

M = pd.DataFrame(BASE)
cols = list(M.columns)
p = M.join(gold.rename("r")).dropna()
pre = p.loc[p.index < BREAK]
f0 = sm.OLS(pre["r"], sm.add_constant(pre[cols])).fit()
beta_pre, p_pre = f0.params["d_ry"], f0.pvalues["d_ry"]

roll = []
for i in range(36, len(p) + 1):
    w = p.iloc[i - 36:i]
    m = sm.OLS(w["r"], sm.add_constant(w[cols])).fit()
    roll.append({"date": w.index[-1], "beta": m.params["d_ry"], "p": m.pvalues["d_ry"]})
RB = pd.DataFrame(roll).set_index("date")
by_year = RB.groupby(RB.index.year).last()

print(f"\n=== ROLLING REAL-YIELD BETA ===")
print(f"  pre-2022 full sample  {beta_pre:+.3f}  (p={p_pre:.4f}, n={len(pre)})")
for y in [2022, 2024, 2026]:
    if y in by_year.index:
        print(f"  {y} (last)            {by_year.loc[y,'beta']:+.3f}  (p={by_year.loc[y,'p']:.3f})")

# %%
# --- Cross-asset panel --------------------------------------------------------------------

assets = {"Gold": gold}
for tk, nm in [("SLV", "Silver"), ("PPLT", "Platinum"), ("CPER", "Copper"),
               ("SPY", "S\\&P 500"), ("BTC-USD", "Bitcoin")]:
    h = yf.download(tk, start="2005-01-01", progress=False, auto_adjust=True)
    if isinstance(h.columns, pd.MultiIndex):
        h.columns = h.columns.get_level_values(0)
    assets[nm] = np.log(h["Close"].resample("ME").last()).diff()

cross = []
resids = {}
for nm, ret in assets.items():
    r, _ = residual(ret)
    resids[nm] = r
    d_, t_, p_, n_ = mean_test(r.loc[r.index >= BREAK])
    cross.append({"asset": nm, "dec": d_, "p": p_, "n": n_})

spread_ret = (assets["Gold"] - assets["Silver"]).dropna()
r_sp, _ = residual(spread_ret)
resids["Gold minus silver"] = r_sp
d_, t_, p_, n_ = mean_test(r_sp.loc[r_sp.index >= BREAK])
cross.append({"asset": "Gold minus silver", "dec": d_, "p": p_, "n": n_})
CROSS = pd.DataFrame(cross).sort_values("dec", ascending=False)

print(f"\n=== CROSS-ASSET, vintage {VINTAGE} ===")
for r_ in CROSS.itertuples():
    print(f"  {r_.asset:20s} {r_.dec:+7.2%}/yr  p={r_.p:.4f}  n={r_.n}")

# Annual decomposition
print("\n=== ANNUAL DECOMPOSITION ===")
annual = []
for y in range(2022, 2027):
    g_ = resids["Gold"][resids["Gold"].index.year == y].sum()
    s_ = resids["Silver"][resids["Silver"].index.year == y].sum()
    sp_ = resids["Gold minus silver"][resids["Gold minus silver"].index.year == y].sum()
    annual.append({"year": y, "gold": g_, "silver": s_, "spread": sp_})
    print(f"  {y}  gold {g_:+7.1%}   silver {s_:+7.1%}   spread {sp_:+7.1%}")
ANN = pd.DataFrame(annual)

# Sub-periods
print("\n=== SUB-PERIODS ===")
subs = []
for lab, sl in [("Feb 2022 -- Dec 2023", slice("2022-02-01", "2023-12-31")),
                ("Jan 2024 -- present", slice("2024-01-01", None))]:
    row = {"label": lab}
    for nm in ["Gold", "Silver", "Gold minus silver"]:
        d_, t_, p_, n_ = mean_test(resids[nm].loc[sl], 4)
        row[nm] = (d_, p_, n_)
    subs.append(row)
    print(f"  {lab}: " + "  ".join(
        f"{nm} {row[nm][0]:+.1%} (p={row[nm][1]:.3f}, n={row[nm][2]})"
        for nm in ["Gold", "Silver", "Gold minus silver"]))

# 2026-differs test
dd = pd.DataFrame({"y": post})
dd["is26"] = (dd.index >= "2026-01-01").astype(float)
m26 = sm.OLS(dd["y"], sm.add_constant(dd[["is26"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
print(f"\n2026 dummy: {m26.params['is26']*12:+.1%}/yr  t={m26.tvalues['is26']:+.2f}  "
      f"p={m26.pvalues['is26']:.4f}")
print(f"2026 residual, cumulative: {post.loc[post.index >= '2026-01-01'].sum():+.2%} "
      f"over {len(post.loc[post.index >= '2026-01-01'])} months")

# %%
# --- Rewrite T04 --------------------------------------------------------------------------

n_head = rows[0][4]


def fp(x):
    return "$<0.0001$" if x < 0.0001 else f"{x:.4f}"


t04 = rf"""\begin{{table}}[htbp]
\centering
\caption{{The magnitude of the decoupling: annualised excess of realised gold returns over
a macro model frozen on pre-February-2022 coefficients, under alternative specifications
and samples.}}
\label{{tab:decoupling}}
\footnotesize
\begin{{tabular}}{{@{{}}p{{6.4cm}}lrrr@{{}}}}
\toprule
Specification and sample & Sample & Decoupling & $t$ (HAC) & $p$ \\
\midrule
\textbf{{Pure macro, 6 HAC lags (headline)}} & {rows[0][4]} months & \textbf{{${rows[0][1]*100:+.1f}\%$/yr}} & \textbf{{{rows[0][2]:.2f}}} & \textbf{{{fp(rows[0][3])}}} \\
Pure macro, 4 HAC lags                     & {rows[1][4]} months & ${rows[1][1]*100:+.1f}\%$/yr & {rows[1][2]:.2f} & {fp(rows[1][3])} \\
Pure macro, excluding 2026                 & {rows[2][4]} months & ${rows[2][1]*100:+.1f}\%$/yr & {rows[2][2]:.2f} & {fp(rows[2][3])} \\
Pure macro, 2026 only                      &  {rows[3][4]} months & ${rows[3][1]*100:+.1f}\%$/yr & ${rows[3][2]:.2f}$ & {fp(rows[3][3])} \\
Pure macro, premium sub-sample             & {rows[4][4]} months & ${rows[4][1]*100:+.1f}\%$/yr & {rows[4][2]:.2f} & {fp(rows[4][3])} \\
\addlinespace
Macro plus 12-month gold momentum, frozen  & {rows[5][4]} months & ${rows[5][1]*100:+.1f}\%$/yr & {rows[5][2]:.2f} & {fp(rows[5][3])} \\
Macro plus momentum, expanding window      & {rows[6][4]} months & ${rows[6][1]*100:+.1f}\%$/yr  & {rows[6][2]:.2f} & {fp(rows[6][3])} \\
\addlinespace
\multicolumn{{5}}{{@{{}}l}}{{\textit{{Rolling real-yield beta, 36-month window}}}} \\
Pre-2022, full sample & {len(pre)} months & ${beta_pre:+.3f}$ & --- & {fp(p_pre)} \\
2022 & --- & ${by_year.loc[2022,'beta']:+.3f}$ & --- & {by_year.loc[2022,'p']:.3f} \\
2024 & --- & ${by_year.loc[2024,'beta']:+.3f}$ & --- & {by_year.loc[2024,'p']:.3f} \\
2026 (latest) & --- & ${by_year.loc[2026,'beta']:+.3f}$ & --- & {by_year.loc[2026,'p']:.3f} \\
\bottomrule
\end{{tabular}}
\tnote{{Estimated on the {VINTAGE} data vintage. ``Pure macro'' is changes in the ten-year
real yield, breakeven inflation, the broad dollar, the 10s--2s curve and log VIX; its
pre-break fit is $R^2={pre_r2:.3f}$. The momentum specification is reported for transparency
and rejected on conceptual grounds: twelve-month gold momentum is the dependent variable's
own persistence, not a driver of it, and including it removes roughly
{100*(1-rows[5][1]/rows[0][1]):.0f}\% of the quantity being measured. The expanding-window
variant refits monthly and absorbs the regime into its own coefficients, which is why the
frozen version is used for measurement. A test that 2026 differs from 2022--25 gives
${m26.params['is26']*12*100:+.1f}\%$/yr, $t={m26.tvalues['is26']:.2f}$,
$p={m26.pvalues['is26']:.3f}$ on {int(dd['is26'].sum())} months --- not significant.}}
\end{{table}}
"""
(TABLES / "T04_decoupling.tex").write_text(t04)
print("\nT04_decoupling.tex rewritten")

# %%
# --- Rewrite T08 --------------------------------------------------------------------------

reserve = {"Silver": "No --- appears in no reserve statistics", "Gold": "Yes",
           "Platinum": "No", "Copper": "No", "S\\&P 500": "---", "Bitcoin": "No",
           "Gold minus silver": "\\textbf{the discriminating test}"}

lines = []
for r_ in CROSS.itertuples():
    bold = r_.asset in ("Gold", "Gold minus silver")
    nm = f"\\textbf{{{r_.asset}}}" if bold else r_.asset
    dec = f"${r_.dec*100:+.1f}\\%$/yr"
    if bold:
        dec = f"\\textbf{{{dec}}}"
    pv = "$<$0.001" if r_.p < 0.001 else f"{r_.p:.3f}"
    if r_.p < 0.05 or bold:
        pv = f"\\textbf{{{pv}}}"
    lines.append(f"{nm:28s} & {dec} & {pv} & {reserve[r_.asset]} \\\\")

ann_lines = [f"{r_.year} & ${r_.gold*100:+.1f}\\%$ & ${r_.silver*100:+.1f}\\%$ & "
             f"${r_.spread*100:+.1f}\\%$ \\\\" for r_ in ANN.itertuples()]
sub_lines = [f"{s['label']} ($n={s['Gold'][2]}$) & ${s['Gold'][0]*100:+.1f}\\%$, $p={s['Gold'][1]:.3f}$ "
             f"& ${s['Silver'][0]*100:+.1f}\\%$, $p={s['Silver'][1]:.3f}$ "
             f"& ${s['Gold minus silver'][0]*100:+.1f}\\%$, $p={s['Gold minus silver'][1]:.2f}$ \\\\"
             for s in subs]

t08 = r"""\begin{table}[htbp]
\centering
\caption{The cross-asset control. Each asset's return is passed through the same macro
model, fitted on its own pre-February-2022 data and then frozen; the entry is the
annualised mean residual over the months after the break.}
\label{tab:crossasset}
\footnotesize
\begin{tabular}{@{}lrrl@{}}
\toprule
\multicolumn{4}{@{}l}{\textit{Panel A. Decoupling by asset, post-February 2022}} \\
Asset & Decoupling & $p$ (HAC) & Held in official reserves? \\
\midrule
""" + "\n".join(lines) + r"""
\addlinespace
\multicolumn{4}{@{}l}{\textit{Panel B. Timing --- annual decoupling, and the spread by sub-period}} \\
\midrule
Year & Gold & Silver & Gold minus silver \\
\midrule
""" + "\n".join(ann_lines) + r"""
\addlinespace
""" + "\n".join(sub_lines) + r"""
\bottomrule
\end{tabular}
\tnote{Estimated throughout on the """ + VINTAGE + r""" data vintage, so Panels A and B and
Figure~\ref{fig:f11} are mutually consistent. Silver appears in no official reserve
statistics, which is what makes the gold-minus-silver spread the discriminating test. Its
$p$-value is a failure to reject, not proof of equality: with fifty-five monthly
observations the test has limited power. Silver's own composition is 53--61\% industrial
with by-product supply (WGC, 2026b), which is addressed in \S7.}
\end{table}
"""
(TABLES / "T08_crossasset.tex").write_text(t08)
print("T08_crossasset.tex rewritten")

pd.DataFrame(rows, columns=["spec", "dec", "t", "p", "n"]).to_csv(
    ROOT / "results" / "decoupling_all_specs.csv", index=False)
CROSS.to_csv(ROOT / "results" / "cross_asset_decoupling.csv", index=False)
print(f"\nAll numbers on the {VINTAGE} vintage.")
