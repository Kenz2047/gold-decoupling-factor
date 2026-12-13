# %% [markdown]
# # 12 - Ablation: what is actually doing the work?
#
# Strategy C in script 11 reaches a Sharpe of 0.89 against 0.48 for buy-and-hold.
# It has three ingredients: a volatility forecast, alternative data inside that
# forecast, and a 12-month momentum gate. Two of the three are standard practice.
#
# This script removes them one at a time. That is the only way to know whether
# the alternative data - the project's actual contribution - is load-bearing or
# decorative, and it is deliberately a test the project can fail.
#
# ## Variants
#
#   0. Buy and hold                          - the benchmark
#   1. Momentum gate only                    - no volatility timing at all
#   2. Trailing volatility + momentum        - volatility timing with NO model
#   3. Modelled volatility (no alt data) + momentum
#   4. Modelled volatility (WITH alt data) + momentum   <- the full strategy
#
# Comparing 4 against 3 isolates the alternative data. Comparing 3 against 2
# isolates the machine learning. Comparing 2 against 1 isolates volatility
# timing itself.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from data_sources import risk_free_rate, weekly_gold_returns

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
VOL_WINDOW = 4
MIN_TRAIN = 156
REFIT_EVERY = 13
COST_BPS = 5.0
TARGET_VOL = 0.15
MAX_LEVERAGE = 1.5
WEEKS = 52.0

# %%
# --- Data --------------------------------------------------------------------------

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
gdf = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)
gold = weekly_gold_returns().reindex(signals.index)
realised_vol = gold.rolling(VOL_WINDOW).std() * np.sqrt(WEEKS)

# Cash is not free. Weights are applied to gold's excess return so that a variant
# sitting in cash earns the bill rate and one running leverage pays for it. Gold's
# return is a log return and the bill rate a simple one; at a weekly rate of about
# 0.08% the two conventions differ in the seventh decimal, which is immaterial here.
rf = risk_free_rate("W-FRI", WEEKS).reindex(signals.index).ffill()

frame = pd.DataFrame({
    "vol_now": realised_vol,
    "vol_lag4": realised_vol.shift(4),
    "vol_lag13": realised_vol.shift(13),
    "abs_ret": gold.abs(),
    "y": realised_vol.shift(-VOL_WINDOW),
})
starts = signals.apply(lambda col: col.first_valid_index())
signal_cols = [c for c in signals.columns
               if starts[c] is not None and starts[c] <= pd.Timestamp("2010-01-01")]
for col in signal_cols:
    frame[f"sig_{col}"] = signals[col]
frame["gdf"] = gdf["gdf_ew"]

data = frame.dropna()
VOL_ONLY = ["vol_now", "vol_lag4", "vol_lag13", "abs_ret"]
WITH_ALT = VOL_ONLY + [f"sig_{c}" for c in signal_cols] + ["gdf"]

print(f"Sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} weeks)")

# %%
# --- Volatility forecasts, with and without the alternative data ---------------------


def walk_forward_vol(cols: list[str]) -> pd.Series:
    preds, dates, model = [], [], None
    for i in range(MIN_TRAIN, len(data)):
        usable = i - VOL_WINDOW
        if usable < MIN_TRAIN // 2:
            continue
        if (i - MIN_TRAIN) % REFIT_EVERY == 0 or model is None:
            train = data.iloc[:usable]
            model = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=15,
                                          random_state=0, n_jobs=-1)
            model.fit(train[cols].values, train["y"].values)
        preds.append(float(model.predict(data.iloc[[i]][cols].values)[0]))
        dates.append(data.index[i])
    return pd.Series(preds, index=pd.DatetimeIndex(dates, name="date")).clip(lower=0.02)


print("Forecasting volatility without alternative data...")
vol_no_alt = walk_forward_vol(VOL_ONLY)
print("Forecasting volatility with alternative data...")
vol_with_alt = walk_forward_vol(WITH_ALT)

idx = vol_with_alt.index
gold_xs = (gold - rf).reindex(idx)          # gold in excess of cash
rf_idx = rf.reindex(idx).fillna(0.0)
momentum_on = ((gold.rolling(52).sum()).reindex(idx) > 0).astype(float)
trailing_vol = realised_vol.reindex(idx).clip(lower=0.02)   # no model, just what is observed

# %%
# --- Build each variant ---------------------------------------------------------------


def run(position: pd.Series, label: str) -> pd.Series:
    """Net return of a position, lagged one week.

    A position decided with information through Friday of week t is held over week
    t+1. Both ingredients make the lag essential: the volatility estimate and the
    52-week momentum sum each contain week t's own return, so pairing them with
    that same return lets the strategy shrink or switch off exactly in the weeks
    it already knows went badly.
    """
    held = position.reindex(idx).fillna(0.0).shift(1)
    turnover = held.diff().abs().fillna(held.abs())
    return (held * gold_xs - turnover * (COST_BPS / 10_000.0)).rename(label)


def scaled(vol_series: pd.Series) -> pd.Series:
    return (TARGET_VOL / vol_series).clip(upper=MAX_LEVERAGE)


variants = {
    "0_buy_and_hold": run(pd.Series(1.0, index=idx), "0"),
    "1_momentum_only": run(momentum_on, "1"),
    "2_trailing_vol_plus_mom": run(scaled(trailing_vol) * momentum_on, "2"),
    "3_modelled_vol_NO_altdata_plus_mom": run(scaled(vol_no_alt) * momentum_on, "3"),
    "4_modelled_vol_WITH_altdata_plus_mom": run(scaled(vol_with_alt) * momentum_on, "4"),
}

# %%
# --- Performance -------------------------------------------------------------------------


def performance(excess: pd.Series, label: str) -> dict:
    """Risk statistics on excess returns, growth statistics on total returns.

    The Sharpe ratio is a reward-per-unit-risk measure and must be built on the
    return above cash. What an investor actually banks, however, is the total, so
    CAGR and drawdown add the bill rate back.
    """
    excess = excess.dropna()
    if len(excess) < 30:
        return {}
    total = excess + rf_idx.reindex(excess.index).fillna(0.0)
    years = len(excess) / WEEKS
    equity = np.exp(total.cumsum())
    return {
        "variant": label, "n": len(excess),
        "cagr": float(np.exp(total.sum() / years) - 1),
        "volatility": float(excess.std() * np.sqrt(WEEKS)),
        "sharpe": float(excess.mean() / excess.std() * np.sqrt(WEEKS)) if excess.std() > 0 else np.nan,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
    }


rows = []
for period, mask in [("full", slice(None)),
                     ("pre-2022", slice(None, BREAK_DATE)),
                     ("post-2022", slice(BREAK_DATE, None))]:
    for label, series in variants.items():
        stats = performance(series.loc[mask], label)
        if stats:
            stats["period"] = period
            rows.append(stats)

perf = pd.DataFrame(rows)[["period", "variant", "n", "cagr", "volatility", "sharpe", "max_drawdown"]]
perf.to_csv(RESULTS_DIR / "ablation_results.csv", index=False)

print("\n=== ABLATION: removing one ingredient at a time ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = perf[perf["period"] == period]
    if block.empty:
        continue
    show = block.copy()
    for col in ["cagr", "volatility", "max_drawdown"]:
        show[col] = (show[col] * 100).round(1).astype(str) + "%"
    show["sharpe"] = show["sharpe"].round(2)
    print(f"\n--- {period} ---")
    print(show[["variant", "n", "cagr", "volatility", "sharpe", "max_drawdown"]].to_string(index=False))

# %%
# --- The decomposition that matters ---------------------------------------------------------

print("\n=== WHAT EACH INGREDIENT IS WORTH (change in Sharpe) ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = perf[perf["period"] == period].set_index("variant")["sharpe"]
    if len(block) < 5:
        continue
    print(f"\n{period}:")
    print(f"   buy and hold                      {block['0_buy_and_hold']:+.2f}")
    print(f"   + momentum gate                   {block['1_momentum_only'] - block['0_buy_and_hold']:+.2f}")
    print(f"   + volatility timing (no model)    {block['2_trailing_vol_plus_mom'] - block['1_momentum_only']:+.2f}")
    print(f"   + machine learning                {block['3_modelled_vol_NO_altdata_plus_mom'] - block['2_trailing_vol_plus_mom']:+.2f}")
    print(f"   + ALTERNATIVE DATA                {block['4_modelled_vol_WITH_altdata_plus_mom'] - block['3_modelled_vol_NO_altdata_plus_mom']:+.2f}")
    print(f"   = final                           {block['4_modelled_vol_WITH_altdata_plus_mom']:+.2f}")

print("\nThe line that matters is 'ALTERNATIVE DATA'. If it is near zero, the")
print("project's own contribution is decorative and the report must say so.")
print(f"\nSaved: {RESULTS_DIR / 'ablation_results.csv'}")
