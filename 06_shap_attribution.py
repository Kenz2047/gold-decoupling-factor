# %% [markdown]
# # 06 - SHAP attribution: which signals drive the model, and when
#
# This answers the two things the presentation promised and nothing else has
# delivered:
#
#   * *"Which of the 6 signals matters most, and when?"*
#   * *"Decompose the post-2022 gold regime: de-dollarisation, geopolitics, or
#     Asian demand"*
#
# ## What SHAP does, and what it does NOT do
#
# SHAP decomposes each individual prediction into per-feature contributions that
# sum to the prediction. It answers **what the model uses**.
#
# It does NOT answer **what works**. The forecasting and backtest results show
# this model has no out-of-sample predictive power, so SHAP here describes how a
# model allocates attention across correlated noise, not a discovered mechanism.
# Reporting it any other way would be dishonest, and a marker who knows SHAP
# would spot the overclaim immediately. Stated plainly: SHAP tells us which
# signals the model leans on; the backtest tells us that leaning on them does not
# pay.
#
# ## Design
#
# Fitted SEPARATELY on pre-2022 and post-2022, because "and when" is the whole
# question. Comparing the two attributions is the regime test: if the alternative
# data genuinely matters more after 2022, its share of attribution should rise.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

from data_sources import weekly_gold_returns

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"

# The three competing theories from the presentation, plus two groups that do not
# belong to any of them but are in the panel. Grouping is set a priori from what
# each signal measures, not from results.
THEORY_MAP = {
    # Theory 1: reserve managers rotating out of the dollar and into gold
    "de-dollarisation": ["cofer_usd_share_chg", "tic_china", "tic_india",
                         "cb_gold_buying", "cb_gold_china", "cb_gold_india"],
    # Theory 2: geopolitical risk premium and fragmentation
    "geopolitical risk": ["gpr", "news_sentiment", "news_volume"],
    # Theory 3: Asian physical demand
    "asian physical demand": ["sge_lbma_premium", "swiss_east_share", "india_demand_season"],
    # Not a theory in the presentation, but the "who is buying now" evidence
    "western flows": ["etf_flow_divergence", "cftc_positioning"],
    # US debt sustainability, listed separately in the presentation
    "us fiscal stress": ["swap_spread"],
}

# %%
# --- Data --------------------------------------------------------------------

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
target = weekly_gold_returns().reindex(signals.index).shift(-1).rename("y")
data = signals.join(target).dropna()

feature_cols = [c for c in signals.columns if c in data.columns]
pre = data.loc[data.index < BREAK_DATE]
post = data.loc[data.index >= BREAK_DATE]

print(f"Full sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} weeks)")
print(f"  pre-2022 : {len(pre)} weeks")
print(f"  post-2022: {len(post)} weeks")
print(f"Features   : {len(feature_cols)}")

if len(pre) < 60 or len(post) < 60:
    raise SystemExit("Not enough observations in one of the sub-periods for a stable fit.")

# %%
# --- Fit and explain, per period ----------------------------------------------


def shap_importance(frame: pd.DataFrame, label: str) -> pd.Series:
    """Mean absolute SHAP value per feature: the average size of each feature's
    contribution to a prediction, in return units."""
    model = RandomForestRegressor(n_estimators=400, max_depth=4, min_samples_leaf=15,
                                  random_state=0, n_jobs=-1)
    model.fit(frame[feature_cols].values, frame["y"].values)

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(frame[feature_cols].values, check_additivity=False)

    importance = pd.Series(np.abs(values).mean(axis=0), index=feature_cols, name=label)
    return importance.sort_values(ascending=False)


print("\nFitting and explaining...")
imp_pre = shap_importance(pre, "pre-2022")
imp_post = shap_importance(post, "post-2022")
imp_all = shap_importance(data, "full")

importance = pd.DataFrame({"full": imp_all, "pre_2022": imp_pre, "post_2022": imp_post})

# Shares make the two periods comparable: absolute SHAP values scale with how
# volatile returns were in each period, so raw magnitudes are not comparable.
shares = importance.div(importance.sum(axis=0), axis=1) * 100.0
shares["change_pp"] = shares["post_2022"] - shares["pre_2022"]

print("\n=== SHAP IMPORTANCE, share of total attribution (%) ===")
print(shares.sort_values("post_2022", ascending=False).round(1).to_string())

importance.to_csv(RESULTS_DIR / "shap_importance_raw.csv")
shares.to_csv(RESULTS_DIR / "shap_importance_shares.csv")

# %%
# --- The decomposition the presentation promised -------------------------------

rows = []
for theory, members in THEORY_MAP.items():
    present = [m for m in members if m in shares.index]
    if not present:
        continue
    rows.append({
        "theory": theory,
        "n_signals": len(present),
        "pre_2022_pct": shares.loc[present, "pre_2022"].sum(),
        "post_2022_pct": shares.loc[present, "post_2022"].sum(),
    })

theories = pd.DataFrame(rows)
theories["change_pp"] = theories["post_2022_pct"] - theories["pre_2022_pct"]
theories = theories.sort_values("post_2022_pct", ascending=False)
theories.to_csv(RESULTS_DIR / "shap_theory_decomposition.csv", index=False)

print("\n=== DECOMPOSITION BY COMPETING THEORY (% of model attribution) ===")
print(theories.round(1).to_string(index=False))
print("\nA theory whose share RISES after 2022 is one the model leans on more in")
print("the new regime. This is attribution, not proof of causation.")

# %%
# --- Figures --------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

top = shares.sort_values("post_2022", ascending=True).tail(12)
y_pos = np.arange(len(top))
axes[0].barh(y_pos - 0.2, top["pre_2022"], height=0.4, label="pre-2022", color="grey")
axes[0].barh(y_pos + 0.2, top["post_2022"], height=0.4, label="post-2022", color="steelblue")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(top.index, fontsize=8)
axes[0].set_xlabel("Share of SHAP attribution (%)")
axes[0].set_title("Signal attribution, before and after Feb-2022")
axes[0].legend(fontsize=9)

t = theories.set_index("theory")
y2 = np.arange(len(t))
axes[1].barh(y2 - 0.2, t["pre_2022_pct"], height=0.4, label="pre-2022", color="grey")
axes[1].barh(y2 + 0.2, t["post_2022_pct"], height=0.4, label="post-2022", color="darkgoldenrod")
axes[1].set_yticks(y2)
axes[1].set_yticklabels(t.index, fontsize=9)
axes[1].set_xlabel("Share of SHAP attribution (%)")
axes[1].set_title("Competing theories")
axes[1].legend(fontsize=9)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "shap_attribution.png", dpi=150)

print(f"\nSaved: {RESULTS_DIR / 'shap_theory_decomposition.csv'}")
print(f"Saved: {RESULTS_DIR / 'shap_attribution.png'}")
print("\nREMINDER for the write-up: the models have no out-of-sample predictive")
print("power, so this shows what the model attends to, not a mechanism that pays.")
