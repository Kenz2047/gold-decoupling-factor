# %% [markdown]
# # 04 - Constructing the Gold Decoupling Factor (GDF)
#
# Turns the weekly panel of alternative-data signals into a single index.
#
# Two constructions, deliberately different in nature:
#
#   * **GDF-PCA (unsupervised).** Extracts the common factor running through the
#     signals. It never looks at gold prices, so it cannot be accused of being
#     fitted to the answer. This is the "index" in the economic sense.
#   * **GDF-ENet (supervised).** Elastic-Net weights chosen to predict next
#     week's gold return. More directly useful for trading, but it must be
#     estimated walk-forward or it is circular.
#
# ## The look-ahead discipline (the part that makes this defensible)
#
# Any weekly value of the GDF must be computable using ONLY information already
# available at that date. Three places where that is easy to get wrong, and how
# each is handled here:
#
#   1. **Standardisation.** Z-scoring on full-sample statistics leaks the future
#      (a 2005 reading would embed 2026 volatility). Uses an EXPANDING window,
#      centred on the median and scaled by the MAD - see 04b for why.
#   2. **PCA loadings.** Fitting PCA once on all data leaks too. Refit on an
#      expanding window; each week is projected using loadings estimated only on
#      prior data. A full-sample version is also produced, clearly labelled, for
#      interpretation only.
#   3. **Supervised weights.** Elastic-Net is refit on an expanding window and
#      only ever trained on returns strictly before the week being scored.
#
# Sign convention: the GDF is anchored so that HIGHER = more "new regime"
# pressure (more geopolitical risk / stress), which should be gold-supportive.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV

from data_sources import weekly_gold_returns

# %%
# --- Configuration -----------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
MIN_TRAIN_WEEKS = 156      # 3 years of warm-up before any out-of-sample value
MIN_STD_WEEKS = 52         # 1 year before a z-score is considered meaningful
ANCHOR_SIGNAL = "gpr"      # sign anchor: higher geopolitical risk => higher GDF

# %%
# --- Load the signal panel and the target --------------------------------------

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
signals = signals.dropna(axis=1, how="all")          # drop signals with no data at all
panel = signals.dropna()                              # weeks where ALL signals are available

print(f"Signals available : {list(signals.columns)}")
print(f"Complete-case panel: {panel.index.min().date()} -> {panel.index.max().date()} "
      f"({len(panel)} weeks, {panel.shape[1]} signals)")

if panel.shape[1] < 2:
    raise SystemExit("Need at least 2 signals to build a composite factor.")

# Target: NEXT week's gold return (what we would actually be forecasting).
# Indexed on the FULL weekly grid, not the complete-case block: the composite
# spans every week where enough signals exist, so the target must too, or the
# diagnostics silently collapse to the shortest signal's window.
gold_ret = weekly_gold_returns().reindex(signals.index)
target_next = gold_ret.shift(-1).rename("gold_return_next")
print(f"Gold return coverage on panel: {gold_ret.notna().sum()} weeks")

# %%
# --- Step 1: point-in-time standardisation --------------------------------------
# Expanding window: at each date, uses only observations up to and including that
# date. The first MIN_STD_WEEKS are dropped as unreliable.

# Centre and scale with the expanding MEDIAN and MAD rather than mean and
# standard deviation. Chosen a priori, before seeing predictive results, for two
# reasons (see 04b for the comparison):
#   * Robustness: the 2008-10 geopolitical spike inflates an expanding mean for
#     years afterwards, pushing every later reading negative. The median barely
#     moves, so one violent episode cannot distort the whole series.
#   * Regime preservation: a rolling window would re-centre on the recent past
#     and print ~zero for a persistently elevated post-2022 regime - erasing the
#     very shift this project measures. An expanding window keeps it.
# Under this choice the post-2022 era has the HIGHEST mean GDF level, which is
# what the economics implies; under mean/std it wrongly appeared to be the lowest.
MAD_TO_SD = 1.4826  # scales a MAD to be comparable with a standard deviation

# Standardise EVERY signal on the full frame, column by column. Standardisation
# is per-column, so it does not need complete rows - and keeping the NaNs lets
# the equal-weighted composite use whatever is available each week instead of
# being truncated to the shortest series.
expanding_centre = signals.expanding(min_periods=MIN_STD_WEEKS).median()
expanding_scale = ((signals - expanding_centre).abs()
                   .expanding(min_periods=MIN_STD_WEEKS).median() * MAD_TO_SD)
z_all = (signals - expanding_centre) / expanding_scale.replace(0, np.nan)

# PCA, unlike an average, requires complete rows.
z = z_all.dropna()

# Winsorise at +/- CLIP_AT before PCA. This is not cosmetic: MAD-scaling does NOT
# deliver unit variance for fat-tailed series. GPR is news-based and very spiky,
# so its MAD is small relative to its standard deviation and MAD-scaling inflates
# its variance (1.66 vs 0.64 for the swap spread). Since PCA maximises explained
# variance, the first component then loads almost entirely on GPR (+0.98) and the
# "composite" is really a single signal wearing a disguise. Clipping the extreme
# tails equalises the scales so every signal can actually contribute, while
# keeping the robustness that motivated median/MAD in the first place.
CLIP_AT = 4.0
z_all = z_all.clip(lower=-CLIP_AT, upper=CLIP_AT)
z = z.clip(lower=-CLIP_AT, upper=CLIP_AT)

print(f"\nStandardised panel (complete-case, used by PCA): {z.index.min().date()} "
      f"-> {z.index.max().date()} ({len(z)} weeks)")
if len(z) < 300:
    print(f"  WARNING: only {len(z)} complete rows. Signals start at different dates, so "
          "requiring all of them at once leaves a short, recent window. PCA results below "
          "are correspondingly unreliable; the equal-weighted composite (which uses whatever "
          "is available each week) is the headline index.")
print("Robust z-score sanity (median-centred, MAD-scaled):")
print(z.agg(["mean", "std"]).round(3).to_string())

# %%
# --- Step 1b: is there a common factor at all? ----------------------------------
# PCA only makes sense if the signals share a latent driver. Test that before
# using it, rather than assuming it.

corr = z_all.corr()  # pairwise-complete: uses each pair's full overlap
off_diagonal = corr.values[np.triu_indices_from(corr.values, k=1)]
mean_abs_corr = float(np.abs(off_diagonal).mean())

print("\n=== Do the signals share a common factor? ===")
print(corr.round(3).to_string())
print(f"\nMean absolute off-diagonal correlation: {mean_abs_corr:.3f}")
if mean_abs_corr < 0.30:
    print("=> WEAK. The signals measure largely independent things, so there is no")
    print("   common factor for PCA to extract. PC1 then degenerates into 'whichever")
    print("   signal has the largest variance', which is not a composite at all.")
    print("   The equal-weighted composite below is used as the headline GDF.")

# %%
# --- Step 1c: GDF-EW, the equal-weighted composite (HEADLINE) -------------------
# Average of the standardised signals, each first oriented so that HIGHER always
# means "more new-regime pressure on gold". Equal weighting assumes no latent
# factor - which is exactly what the correlation matrix above supports - and it
# is fully transparent: no estimated parameters, so nothing to overfit.
#
# Signs are set a priori on economic reasoning, NOT fitted to returns:
SIGNAL_SIGNS = {
    # More geopolitical risk -> more safe-haven demand for gold.
    "gpr": +1,
    # The "divergence" is Western ETF investors NOT buying while gold rises, so
    # WEAKER ETF flows mean MORE decoupling. Hence the inverted sign.
    "etf_flow_divergence": -1,
    # A wider term premium / swap spread signals fiscal and duration stress,
    # part of the debasement narrative that supports gold.
    "swap_spread": +1,
    # AMBIGUOUS by construction: speculative length is partly endogenous
    # (speculators react to price as well as anticipating it), so a crowded long
    # can read as either momentum (+) or reversal risk (-). Treated as
    # speculative demand (+) but flagged; it is also kept as a standalone model
    # feature in 05 so the model can learn its true sign.
    "cftc_positioning": +1,
    # Faster central-bank gold accumulation is the core of the thesis.
    "cb_gold_buying": +1,
    "cb_gold_china": +1,
    "cb_gold_india": +1,
    # De-dollarisation: reserve managers rotating OUT of US Treasuries is the
    # mirror image of rotating INTO gold, so a FALL in holdings is the
    # gold-supportive signal. Hence the inverted sign.
    "tic_china": -1,
    "tic_india": -1,
    # A FALLING dollar share of world reserves is de-dollarisation, which is the
    # gold-supportive direction - hence the inverted sign on the change.
    "cofer_usd_share_chg": -1,
    # Peak Indian festival / wedding months mean stronger physical demand.
    "india_demand_season": +1,
    # A larger share of Swiss refined metal heading to China, Hong Kong and India
    # is the physical leg of the eastward pivot.
    "swiss_east_share": +1,
    # A wider Shanghai premium over London means Chinese buyers are paying up for
    # physical metal - the clearest real-time read on Chinese demand.
    "sge_lbma_premium": +1,
    # RavenPack event sentiment is scored FOR GOLD, so positive means the news is
    # gold-supportive.
    "news_sentiment": +1,
    # AMBIGUOUS, like cftc_positioning: heavy coverage signals that gold is
    # salient, which fits "regime pressure" (+1 here), but attention spikes can
    # equally mark crowded tops. Set a priori and flagged; the model sees it
    # separately in 05 and can learn its true sign.
    "news_volume": +1,
}

# Signals that enter the headline composite. cb_gold_china and cb_gold_india are
# excluded because they are already inside cb_gold_buying (correlation 0.52):
# including them as well would weight China and India twice. They remain
# available as standalone model features in 05.
COMPOSITE_EXCLUDE = {"cb_gold_china", "cb_gold_india"}
composite_cols = [c for c in z.columns if c not in COMPOSITE_EXCLUDE]

signs = pd.Series({c: SIGNAL_SIGNS.get(c, +1) for c in composite_cols})
missing_signs = [c for c in composite_cols if c not in SIGNAL_SIGNS]
if missing_signs:
    print(f"\nWARNING: no a priori sign defined for {missing_signs}; defaulting to +1.")

# Average over the signals AVAILABLE at each date rather than requiring all of
# them. Complete-case would let one short series (central-bank gold starts 2016)
# truncate the whole panel - it cut the sample from 950 weeks to 403 and left
# only 30 pre-2022 observations. A minimum count keeps early weeks honest.
MIN_SIGNALS_FOR_COMPOSITE = 3
oriented = z_all[composite_cols] * signs
available = oriented.notna().sum(axis=1)
gdf_ew = oriented.mean(axis=1).where(available >= MIN_SIGNALS_FOR_COMPOSITE).dropna().rename("gdf_ew")

print(f"\nComposite built from {len(composite_cols)} signals "
      f"(excluded as double-counting: {sorted(COMPOSITE_EXCLUDE & set(z.columns))})")
print(f"Signals available per week: min={int(available.min())}, max={int(available.max())}")

print("\n=== GDF-EW (equal-weighted composite, headline index) ===")
print("Signs applied:", {c: int(signs[c]) for c in composite_cols})
print(f"Coverage: {gdf_ew.index.min().date()} -> {gdf_ew.index.max().date()} ({len(gdf_ew)} weeks)")
for era in ["2008-2011", "2012-2016", "2017-2021", "2022-2026"]:
    a, b = era.split("-")
    sub = gdf_ew[a:b]
    if len(sub):
        print(f"  mean {era}: {sub.mean():+.2f}")

# %%
# --- Step 2a: GDF-PCA, full sample (INTERPRETATION ONLY) ------------------------
# Uses all data at once, so it must NOT be used for backtesting. It exists to
# read the loadings: what does the common factor actually represent?

pca_full = PCA(n_components=min(3, z.shape[1]))
scores_full = pca_full.fit_transform(z.values)

# Anchor the sign so a positive GDF means "more regime pressure".
anchor = ANCHOR_SIGNAL if ANCHOR_SIGNAL in z.columns else z.columns[0]
anchor_idx = list(z.columns).index(anchor)
sign = np.sign(pca_full.components_[0, anchor_idx]) or 1.0

gdf_pca_full = pd.Series(scores_full[:, 0] * sign, index=z.index, name="gdf_pca_insample")

print("\n=== GDF-PCA (full sample, interpretation only) ===")
print(f"Explained variance by PC1: {pca_full.explained_variance_ratio_[0]:.1%}")
if len(pca_full.explained_variance_ratio_) > 1:
    print(f"                      PC2: {pca_full.explained_variance_ratio_[1]:.1%}")
print(f"\nPC1 loadings (sign-anchored on '{anchor}'):")
for col, load in zip(z.columns, pca_full.components_[0] * sign):
    print(f"  {col:24s} {load:+.3f}")

# %%
# --- Step 2b: GDF-PCA, expanding window (OUT-OF-SAMPLE SAFE) --------------------
# For each week t >= MIN_TRAIN_WEEKS: fit PCA on z[:t], then project z[t].
# Loadings therefore only ever use information available before scoring.

# With signals of different vintages the complete-case block can be too short to
# support an expanding-window fit at all. Skip rather than emit an empty series.
PCA_VIABLE = len(z) >= MIN_TRAIN_WEEKS + 50
if not PCA_VIABLE:
    print(f"\nSKIPPING PCA / Elastic-Net: only {len(z)} complete-case weeks, which is below "
          f"the {MIN_TRAIN_WEEKS + 50} needed for an expanding-window fit. This is the same "
          "issue as the correlation diagnostic - the signals simply do not line up on a "
          "common window. GDF-EW is the headline index and is unaffected.")

oos_values, oos_dates = [], []
prev_loading = None

for i in (range(MIN_TRAIN_WEEKS, len(z)) if PCA_VIABLE else []):
    train = z.iloc[:i]                     # strictly prior weeks
    model = PCA(n_components=1).fit(train.values)
    loading = model.components_[0]

    # Keep the sign stable across refits: anchor first, then align to previous
    # refit so the series does not flip sign arbitrarily from week to week.
    s = np.sign(loading[anchor_idx]) or 1.0
    loading = loading * s
    if prev_loading is not None and np.dot(loading, prev_loading) < 0:
        loading = -loading
    prev_loading = loading

    centred = z.iloc[i].values - train.values.mean(axis=0)
    oos_values.append(float(np.dot(centred, loading)))
    oos_dates.append(z.index[i])

gdf_pca_oos = pd.Series(oos_values, index=pd.DatetimeIndex(oos_dates, name="date"),
                        name="gdf_pca_oos")

print("\n=== GDF-PCA (expanding window, out-of-sample safe) ===")
if len(gdf_pca_oos):
    print(f"Coverage: {gdf_pca_oos.index.min().date()} -> {gdf_pca_oos.index.max().date()} "
          f"({len(gdf_pca_oos)} weeks)")
else:
    print("  not produced (see skip note above)")

# %%
# --- Step 3: GDF-ENet, supervised and walk-forward ------------------------------
# Elastic-Net weights fitted to predict NEXT week's gold return, refit on an
# expanding window. Trained only on returns strictly before the scored week.
# Elastic-Net (rather than OLS) because it shrinks and drops weak signals, which
# matters once the panel grows to six correlated signals.

enet_values, enet_dates, enet_coefs = [], [], []

for i in (range(MIN_TRAIN_WEEKS, len(z)) if PCA_VIABLE else []):
    train_x = z.iloc[:i]
    train_y = target_next.reindex(train_x.index)
    ok = train_y.notna()
    if ok.sum() < MIN_TRAIN_WEEKS // 2:
        continue

    model = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, max_iter=5000, random_state=0)
    model.fit(train_x[ok].values, train_y[ok].values)

    enet_values.append(float(model.predict(z.iloc[[i]].values)[0]))
    enet_dates.append(z.index[i])
    enet_coefs.append(model.coef_)

gdf_enet = pd.Series(enet_values, index=pd.DatetimeIndex(enet_dates, name="date"),
                     name="gdf_enet_oos")
coef_history = pd.DataFrame(enet_coefs, index=gdf_enet.index, columns=z.columns)

print("\n=== GDF-ENet (walk-forward, supervised) ===")
if len(gdf_enet):
    print(f"Coverage: {gdf_enet.index.min().date()} -> {gdf_enet.index.max().date()} ({len(gdf_enet)} weeks)")
    print("Average Elastic-Net weight per signal (0 => dropped by the penalty):")
    print(coef_history.mean().round(5).to_string())
else:
    print("  not produced (see skip note above)")

# %%
# --- Step 4: diagnostics --------------------------------------------------------
# The honest test of an index: does it relate to NEXT week's return (which it
# could not have seen), and does that relationship differ pre/post 2022?

gdf = pd.DataFrame({"gdf_ew": gdf_ew}).join(
    pd.DataFrame({"gdf_pca_oos": gdf_pca_oos, "gdf_enet_oos": gdf_enet}), how="left"
).join(gdf_pca_full, how="left").join(target_next, how="left")

rows = []
for name in ["gdf_ew", "gdf_pca_oos", "gdf_enet_oos"]:
    for label, sub in [("full", gdf),
                       ("pre-2022", gdf.loc[gdf.index < BREAK_DATE]),
                       ("post-2022", gdf.loc[gdf.index >= BREAK_DATE])]:
        s = sub[[name, "gold_return_next"]].dropna()
        rows.append({"gdf": name, "period": label, "n": len(s),
                     "corr_with_next_week_return": s.corr().iloc[0, 1] if len(s) > 2 else np.nan})

diag = pd.DataFrame(rows)
print("\n=== Correlation with NEXT week's gold return (out-of-sample) ===")
print(diag.round(4).to_string(index=False))

gdf.to_csv(CLEAN_DIR / "gdf_index_weekly.csv")
diag.to_csv(RESULTS_DIR / "gdf_diagnostics.csv", index=False)
coef_history.to_csv(RESULTS_DIR / "gdf_enet_coefficients.csv")

# %%
# --- Step 5: figure -------------------------------------------------------------

# gold_ret holds LOG returns, so the cumulative level is exp(cumulative sum),
# not the product of (1 + r).
gold_level = np.exp(gold_ret.reindex(gdf.index).fillna(0).cumsum())

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

axes[0].plot(gdf.index, gdf["gdf_ew"], color="steelblue", linewidth=1, label="GDF-EW (equal-weighted, headline)")
axes[0].plot(gdf.index, gdf["gdf_pca_oos"], color="grey", linewidth=0.7, alpha=0.6, label="GDF-PCA (rejected: no common factor)")
axes[0].axhline(0, color="grey", linewidth=0.8)
axes[0].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1, label="Feb-2022")
axes[0].set_ylabel("GDF")
axes[0].set_title("Gold Decoupling Factor and cumulative gold performance")
axes[0].legend(loc="upper left", fontsize=9)

axes[1].plot(gold_level.index, gold_level.values, color="darkgoldenrod", label="Gold (cumulative, LBMA)")
axes[1].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
axes[1].set_ylabel("Gold, cumulative")
axes[1].set_xlabel("Date")
axes[1].legend(loc="upper left", fontsize=9)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "gdf_index.png", dpi=150)
print(f"\nSaved: {RESULTS_DIR / 'gdf_index.png'}")
print(f"Saved: {CLEAN_DIR / 'gdf_index_weekly.csv'}")
print("\nNOTE: gdf_pca_insample is for reading loadings only - never backtest on it.")
