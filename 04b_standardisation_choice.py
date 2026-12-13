# %% [markdown]
# # 04b - Choosing the standardisation method
#
# Signals arrive in incompatible units (index points, basis points, USD), so
# they must be put on a common scale before PCA. That choice is not cosmetic:
# it decides whether a persistent regime shift survives into the GDF or gets
# erased. Three candidates, all strictly point-in-time (no future data):
#
#   1. **Expanding mean/std** - uses all history to date. Preserves a persistent
#      level shift, but a single violent early episode (the 2008-10 geopolitical
#      spike) inflates the mean for years, so later readings drift negative.
#   2. **Expanding median/MAD (robust)** - same logic, but the centre and scale
#      are computed with the median and the median absolute deviation, so an
#      early outlier episode cannot dominate. Keeps the regime signal, removes
#      the outlier-driven drift.
#   3. **Rolling 5-year mean/std** - stable and comparable through time, BUT it
#      re-centres on the recent past. If geopolitical risk is persistently high
#      after 2022, a rolling window treats that as the new normal and prints
#      ~zero - erasing exactly the regime shift this project is trying to
#      measure. Included to demonstrate why it is rejected.
#
# The test that decides it: does the resulting GDF predict NEXT week's gold
# return out-of-sample, and does the pre/post-2022 contrast survive?

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from data_sources import weekly_gold_returns

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
MIN_TRAIN_WEEKS = 156
MIN_STD_WEEKS = 52
ROLLING_WEEKS = 260          # 5 years
ANCHOR_SIGNAL = "gpr"
MAD_TO_SD = 1.4826           # scales MAD to be comparable with a standard deviation

# %%
# --- Load ----------------------------------------------------------------------

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
panel = signals.dropna(axis=1, how="all").dropna()
target_next = weekly_gold_returns().reindex(panel.index).shift(-1).rename("gold_return_next")

print(f"Panel: {panel.index.min().date()} -> {panel.index.max().date()} "
      f"({len(panel)} weeks, {panel.shape[1]} signals: {list(panel.columns)})")

# %%
# --- The three standardisations -------------------------------------------------


def standardise(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """All three are causal: every value uses only data up to and including that week."""
    if method == "expanding_mean_std":
        centre = df.expanding(min_periods=MIN_STD_WEEKS).mean()
        scale = df.expanding(min_periods=MIN_STD_WEEKS).std()
    elif method == "expanding_median_mad":
        centre = df.expanding(min_periods=MIN_STD_WEEKS).median()
        scale = (df - centre).abs().expanding(min_periods=MIN_STD_WEEKS).median() * MAD_TO_SD
    elif method == "rolling_5y_mean_std":
        centre = df.rolling(ROLLING_WEEKS, min_periods=MIN_STD_WEEKS).mean()
        scale = df.rolling(ROLLING_WEEKS, min_periods=MIN_STD_WEEKS).std()
    else:
        raise ValueError(method)
    return ((df - centre) / scale.replace(0, np.nan)).dropna()


def gdf_expanding_pca(z: pd.DataFrame) -> pd.Series:
    """Expanding-window PCA: each week is scored with loadings fitted on prior weeks only."""
    anchor = ANCHOR_SIGNAL if ANCHOR_SIGNAL in z.columns else z.columns[0]
    anchor_idx = list(z.columns).index(anchor)
    values, dates, prev = [], [], None

    for i in range(MIN_TRAIN_WEEKS, len(z)):
        train = z.iloc[:i]
        loading = PCA(n_components=1).fit(train.values).components_[0]
        loading = loading * (np.sign(loading[anchor_idx]) or 1.0)
        if prev is not None and np.dot(loading, prev) < 0:
            loading = -loading
        prev = loading
        values.append(float(np.dot(z.iloc[i].values - train.values.mean(axis=0), loading)))
        dates.append(z.index[i])

    return pd.Series(values, index=pd.DatetimeIndex(dates, name="date"))


# %%
# --- Build and evaluate each --------------------------------------------------

methods = ["expanding_mean_std", "expanding_median_mad", "rolling_5y_mean_std"]
gdfs, rows = {}, []

for method in methods:
    z = standardise(panel, method)
    gdf = gdf_expanding_pca(z)
    gdfs[method] = gdf

    # Drift diagnostic: how much does the MEAN LEVEL wander between eras? A
    # well-behaved series should not have era means far from zero purely because
    # of when the sample started.
    eras = {"2008-2011": gdf["2008":"2011"], "2012-2016": gdf["2012":"2016"],
            "2017-2021": gdf["2017":"2021"], "2022-2026": gdf["2022":"2026"]}
    era_means = {k: v.mean() for k, v in eras.items() if len(v)}
    drift = max(era_means.values()) - min(era_means.values())

    # Predictive test
    joined = pd.DataFrame({"gdf": gdf}).join(target_next, how="inner").dropna()
    res = {"method": method, "drift_range": drift,
           "era_means": {k: round(v, 2) for k, v in era_means.items()}}
    for label, sub in [("pre", joined.loc[joined.index < BREAK_DATE]),
                       ("post", joined.loc[joined.index >= BREAK_DATE])]:
        r, p = stats.pearsonr(sub["gdf"], sub["gold_return_next"])
        res[f"{label}_r"], res[f"{label}_p"], res[f"{label}_n"] = r, p, len(sub)
    rows.append(res)

summary = pd.DataFrame(rows)

print("\n=== Level drift between eras (lower = more comparable through time) ===")
for r in rows:
    print(f"\n{r['method']}:")
    print(f"   era means : {r['era_means']}")
    print(f"   drift range: {r['drift_range']:.2f}")

print("\n=== Predictive power: correlation with NEXT week's gold return ===")
print(summary[["method", "pre_r", "pre_p", "pre_n", "post_r", "post_p", "post_n"]]
      .round(4).to_string(index=False))

summary.drop(columns=["era_means"]).to_csv(RESULTS_DIR / "gdf_standardisation_comparison.csv", index=False)

# %%
# --- Figure ---------------------------------------------------------------------

fig, axes = plt.subplots(len(methods), 1, figsize=(12, 9), sharex=True)
for ax, method in zip(axes, methods):
    ax.plot(gdfs[method].index, gdfs[method].values, linewidth=0.9, color="steelblue")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
    ax.set_ylabel(method.replace("_", "\n"), fontsize=8)
axes[0].set_title("GDF under three point-in-time standardisations (dashed line = Feb-2022)")
axes[-1].set_xlabel("Date")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "gdf_standardisation_comparison.png", dpi=150)
print(f"\nSaved: {RESULTS_DIR / 'gdf_standardisation_comparison.png'}")
