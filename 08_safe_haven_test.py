# %% [markdown]
# # 08 - Is gold still a safe haven? (Baur & McDermott, 2010)
#
# Baur & McDermott (2010, *Journal of Banking & Finance*) - a paper already in
# the project's reference list - test whether gold protects investors precisely
# when markets fall, rather than merely being uncorrelated on average. Over
# 1979-2009 they find gold is a hedge and a safe haven for the US and major
# European markets, but not for Australia, Canada, Japan or the BRICs.
#
# ## Their definitions, which this script implements
#
#   * **Hedge** - uncorrelated or negatively correlated with the reference asset
#     ON AVERAGE.
#   * **Weak safe haven** - UNCORRELATED with the reference asset specifically
#     during extreme falls: it holds its value while the other asset drops.
#   * **Strong safe haven** - NEGATIVELY correlated during extreme falls: it
#     actively gains while the other asset drops.
#
# Severity is captured by progressively deeper quantiles of the reference
# asset's return distribution.
#
# ## The model
#
#     r_gold,t = c + a1*r_ref,t
#                  + a2*r_ref,t*D(q10) + a3*r_ref,t*D(q5) + a4*r_ref,t*D(q1) + e
#
# where D(q) is 1 when the reference return sits in its lowest q% of outcomes.
# a1 tests the hedge; the interaction terms test the safe haven. Because the
# indicators nest, the total sensitivity in a 1% crash is a1+a2+a3+a4.
#
# ## Why this matters here
#
# The project argues gold entered a new regime after 2022. If so, its safe-haven
# behaviour is exactly where that should show up - and it is a property nothing
# else in the project tests. The extension beyond Baur & McDermott: as well as
# equities, gold is tested against **US Treasuries and the dollar**, because the
# thesis is specifically about rotation away from US assets.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf

from data_sources import fetch_fred_series, fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
QUANTILES = [0.10, 0.05, 0.01]
START = "2004-01-01"
HAC_LAGS = 5           # Newey-West: returns are heteroskedastic and mildly autocorrelated

# %%
# --- Data ----------------------------------------------------------------------
# Weekly, to match the rest of the project. Baur & McDermott run daily, weekly
# and monthly; weekly is the middle case and the one the GDF is built on.

gold = fetch_lbma_gold_pm().resample("W-FRI").last()
gold_ret = np.log(gold).diff().rename("gold")


def yahoo_weekly_returns(ticker: str, label: str) -> pd.Series:
    data = yf.download(ticker, start=START, progress=False, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    weekly = data["Close"].resample("W-FRI").last()
    return np.log(weekly).diff().rename(label)


references = {}
for ticker, label in [("^GSPC", "sp500"), ("^STOXX50E", "eurostoxx"),
                      ("TLT", "us_treasuries"), ("^FTSE", "ftse100")]:
    try:
        series = yahoo_weekly_returns(ticker, label)
        if series.notna().sum() > 200:
            references[label] = series
    except Exception as exc:  # noqa: BLE001
        print(f"  ({label} unavailable: {exc})")

# The dollar: a rising index is dollar strength, so "extreme falls" for this
# reference means dollar weakness - the de-dollarisation direction.
dollar = fetch_fred_series("DTWEXBGS").resample("W-FRI").last()
references["usd_index"] = np.log(dollar).diff().rename("usd_index")

print(f"Reference assets: {list(references)}")

# %%
# --- The test ------------------------------------------------------------------


def safe_haven_test(gold_returns: pd.Series, ref_returns: pd.Series, label: str) -> dict:
    """Run the Baur-McDermott regression and classify the result.

    Quantile thresholds are computed on the sample being tested, as in the
    original paper. That makes this a descriptive characterisation of the
    period, not a real-time trading rule.
    """
    frame = pd.DataFrame({"gold": gold_returns, "ref": ref_returns}).dropna()
    if len(frame) < 80:
        return {}

    design = pd.DataFrame({"ref": frame["ref"]}, index=frame.index)
    for q in QUANTILES:
        threshold = frame["ref"].quantile(q)
        design[f"ref_q{int(q * 100)}"] = frame["ref"] * (frame["ref"] <= threshold)

    model = sm.OLS(frame["gold"], sm.add_constant(design)).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}
    )

    a1 = model.params["ref"]
    p1 = model.pvalues["ref"]
    extreme = a1 + sum(model.params[f"ref_q{int(q * 100)}"] for q in QUANTILES)

    # Hedge: not significantly positive on average.
    hedge = "yes" if (a1 <= 0 or p1 > 0.10) else "no"

    # Safe haven, judged on total sensitivity in the deepest (1%) crashes.
    q1_coef = model.params["ref_q1"]
    q1_p = model.pvalues["ref_q1"]
    if extreme < 0 and q1_p < 0.10:
        haven = "STRONG"
    elif extreme <= 0.05:
        haven = "weak"
    else:
        haven = "no"

    return {
        "reference": label, "n": len(frame),
        "a1_hedge": a1, "a1_p": p1,
        "a_q10": model.params["ref_q10"], "a_q5": model.params["ref_q5"],
        "a_q1": q1_coef, "a_q1_p": q1_p,
        "total_in_crash": extreme,
        "hedge": hedge, "safe_haven": haven,
    }


rows = []
for label, ref in references.items():
    for period, mask in [("full", slice(None)),
                         ("pre-2022", slice(None, BREAK_DATE)),
                         ("post-2022", slice(BREAK_DATE, None))]:
        result = safe_haven_test(gold_ret.loc[mask], ref.loc[mask], label)
        if result:
            result["period"] = period
            rows.append(result)

results = pd.DataFrame(rows)[
    ["reference", "period", "n", "a1_hedge", "a1_p", "a_q10", "a_q5", "a_q1", "a_q1_p",
     "total_in_crash", "hedge", "safe_haven"]
]
results.to_csv(RESULTS_DIR / "safe_haven_test.csv", index=False)

# %%
# --- Report ---------------------------------------------------------------------

print("\n=== BAUR-McDERMOTT SAFE HAVEN TEST (weekly) ===")
print("a1 < 0 => hedge on average | total_in_crash < 0 => STRONG safe haven\n")

for ref in results["reference"].unique():
    block = results[results["reference"] == ref]
    print(f"--- {ref} ---")
    show = block[["period", "n", "a1_hedge", "a1_p", "total_in_crash", "hedge", "safe_haven"]].copy()
    for col in ["a1_hedge", "total_in_crash"]:
        show[col] = show[col].round(3)
    show["a1_p"] = show["a1_p"].round(3)
    print(show.to_string(index=False))
    print()

print("=== DID GOLD'S SAFE-HAVEN ROLE CHANGE AFTER 2022? ===")
pivot = results.pivot_table(index="reference", columns="period", values="total_in_crash")
if {"pre-2022", "post-2022"}.issubset(pivot.columns):
    pivot["change"] = pivot["post-2022"] - pivot["pre-2022"]
    print(pivot.round(3).to_string())
    print("\nA MORE NEGATIVE value after 2022 means gold protects better in crashes")
    print("than it used to. A less negative or positive value means the opposite.")

print(f"\nSaved: {RESULTS_DIR / 'safe_haven_test.csv'}")
print("\nNOTE: quantile thresholds are in-sample, following the original paper, so")
print("this characterises each period rather than defining a tradable rule.")
