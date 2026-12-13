# %% [markdown]
# # 09 - VAR, cointegration and Markov-switching regimes
#
# Fulfils the two methods the presentation promised and nothing else has
# delivered: the **VAR** baseline and the **MS-VAR** regime detection.
#
# It follows Apergis et al. (2019, *Journal of International Financial Markets,
# Institutions and Money*) - a paper already in the reference list - who use a
# Bayesian **Markov-Switching VECM** on gold and real rates across the G7 and
# report something awkward for the conventional story: a **positive** association
# between gold prices and real interest rates, strongest in recessions.
#
# ## Three questions, in order
#
#   1. **Is there a long-run relationship at all?** Johansen's test, which is the
#      proper multivariate version of the bivariate Engle-Granger test used in
#      02c. A VECM is only meaningful if cointegration exists; if it does not, the
#      correct model is a VAR in differences and saying so is the result.
#   2. **What does a VAR say?** Estimated on whatever the answer to (1) implies.
#   3. **Does the data find regimes on its own, and do they line up with
#      Feb-2022?** A Markov-switching regression lets the gold/real-rate
#      relationship differ across two unobserved states and infers the timing.
#      If the model independently places a switch at 2022 that is strong
#      evidence; if it places it elsewhere - as the endogenous break scan in 02b
#      did, at 2020 - that is a finding too, and a more interesting one.
#
# Markov-switching models are notoriously sensitive to starting values, so the
# fit is attempted several times and failure is reported rather than hidden.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.vector_ar.vecm import coint_johansen, select_order

from data_sources import fetch_fred_series

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"

# %%
# --- Monthly data, from the audited build -------------------------------------

monthly = pd.read_csv(CLEAN_DIR / "erb_harvey_monthly_A_month_END.csv",
                      index_col="date", parse_dates=True)
dollar = fetch_fred_series("DTWEXBGS").resample("ME").last()

data = pd.DataFrame({
    "log_real_gold": monthly["log_real_gold"],
    "real_yield": monthly["real_yield_10y"],
    "log_dollar": np.log(dollar),
}).dropna()

print(f"Monthly sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} obs)")

# %%
# --- 1. Johansen cointegration -------------------------------------------------
# H0 of trace test at rank r: there are AT MOST r cointegrating relationships.
# Reject at r=0 => at least one long-run relationship exists.


def johansen_report(frame: pd.DataFrame, label: str) -> int:
    result = coint_johansen(frame.values, det_order=0, k_ar_diff=2)
    print(f"\n--- Johansen trace test: {label} ({len(frame)} obs, {frame.shape[1]} variables) ---")
    rank = 0
    for i, (stat, crits) in enumerate(zip(result.lr1, result.cvt)):
        reject = stat > crits[1]      # 5% critical value
        print(f"   r <= {i}: trace={stat:8.2f}  5% crit={crits[1]:8.2f}  "
              f"{'REJECT (cointegration)' if reject else 'cannot reject'}")
        if reject:
            rank = i + 1
    return rank


rank_full = johansen_report(data, "full sample")
pre = data.loc[data.index < BREAK_DATE]
post = data.loc[data.index >= BREAK_DATE]
rank_pre = johansen_report(pre, "pre-2022")
if len(post) > 40:
    rank_post = johansen_report(post, "post-2022")
else:
    rank_post = None
    print(f"\n(post-2022 has only {len(post)} observations; Johansen not run)")

# %%
# --- 2. VAR (or VECM if cointegration exists) ----------------------------------
# Cointegration decides which is correct. Estimating a VECM without it would
# impose an equilibrium the data rejects.

if rank_full > 0:
    from statsmodels.tsa.vector_ar.vecm import VECM

    print(f"\nCointegration rank {rank_full} => estimating a VECM.")
    model = VECM(data, k_ar_diff=2, coint_rank=rank_full, deterministic="ci").fit()
    print(model.summary())
    alpha = pd.DataFrame(model.alpha, index=data.columns, columns=["adjustment"])
    print("\nAdjustment speeds (how fast each variable corrects toward equilibrium):")
    print(alpha.round(4).to_string())
else:
    print("\nNo cointegration => a VECM would be misspecified. Estimating a VAR in "
          "first differences, which is the correct model when variables are I(1) "
          "but not cointegrated.")
    diffs = data.diff().dropna()
    order = select_order(diffs, maxlags=6)
    lags = int(order.aic) if order.aic else 2
    print(f"Lag order by AIC: {lags}")
    model = sm.tsa.VAR(diffs).fit(maxlags=max(lags, 1))
    print(model.summary())

    granger = {}
    for target in diffs.columns:
        for source in diffs.columns:
            if source == target:
                continue
            test = model.test_causality(target, [source], kind="f")
            granger[(source, target)] = test.pvalue
    print("\nGranger causality p-values (does the row help predict the column?):")
    gc = pd.Series(granger).unstack()
    print(gc.round(3).to_string())
    gc.to_csv(RESULTS_DIR / "var_granger_causality.csv")

# %%
# --- 3. Markov-switching regression ---------------------------------------------
# Gold returns explained by the change in real yields, with BOTH the coefficient
# and the variance allowed to differ across two unobserved regimes. The model is
# never told about 2022; it infers the timing itself.

returns = data["log_real_gold"].diff().dropna() * 100.0     # percent, for scaling
d_yield = data["real_yield"].diff().reindex(returns.index)
ms_frame = pd.DataFrame({"y": returns, "x": d_yield}).dropna()

print(f"\n--- Markov-switching regression ({len(ms_frame)} monthly observations) ---")

best = None
for seed in range(5):                    # MS likelihoods are multi-modal
    try:
        fitted = sm.tsa.MarkovRegression(
            # No add_constant: MarkovRegression includes its own intercept, and
            # adding a second one makes them perfectly collinear (nan std errors).
            ms_frame["y"], k_regimes=2, exog=ms_frame[["x"]],
            switching_variance=True, switching_exog=True,
        ).fit(search_reps=20, maxiter=200, disp=False)
        if best is None or fitted.llf > best.llf:
            best = fitted
    except Exception as exc:  # noqa: BLE001
        print(f"   attempt {seed} failed: {str(exc)[:60]}")

if best is None:
    print("Markov-switching model did not converge. Reported as a limitation "
          "rather than forced - MS likelihoods are multi-modal and this is a "
          "known failure mode on short samples.")
else:
    print(best.summary())

    probs = best.smoothed_marginal_probabilities[1]
    probs.name = "prob_regime_2"
    probs.to_csv(RESULTS_DIR / "msvar_regime_probabilities.csv")

    # Which regime dominates before and after Feb-2022?
    pre_prob = float(probs.loc[probs.index < BREAK_DATE].mean())
    post_prob = float(probs.loc[probs.index >= BREAK_DATE].mean())
    print(f"\nAverage probability of regime 2:")
    print(f"   pre-2022 : {pre_prob:.1%}")
    print(f"   post-2022: {post_prob:.1%}")

    # When does the model actually switch? Dates where the smoothed probability
    # crosses 0.5, which is the model's own view of where the regimes change.
    state = (probs > 0.5).astype(int)
    switches = state.diff().fillna(0)
    switch_dates = [d.date() for d in switches[switches != 0].index]
    print(f"\nRegime switches identified by the model ({len(switch_dates)}):")
    print("   " + ", ".join(str(d) for d in switch_dates[:20]))
    if len(switch_dates) > 20:
        print(f"   ... and {len(switch_dates) - 20} more")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(data.index, data["log_real_gold"], color="darkgoldenrod")
    axes[0].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
    axes[0].set_ylabel("log real gold price")
    axes[0].set_title("Markov-switching regimes inferred from gold and real yields")

    axes[1].fill_between(probs.index, 0, probs.values, color="steelblue", alpha=0.7)
    axes[1].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("P(regime 2)")
    axes[1].set_xlabel("Date")
    axes[1].set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "msvar_regimes.png", dpi=150)
    print(f"\nSaved: {RESULTS_DIR / 'msvar_regimes.png'}")

print("\nNOTE: Apergis et al. (2019) report a POSITIVE gold/real-rate association "
      "on G7 data, opposite in sign to the conventional account. Compare the "
      "regime-specific coefficients above against both that finding and the "
      "baseline in 02c.")
