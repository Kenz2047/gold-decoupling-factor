# %% [markdown]
# # 11 - Combining what actually worked
#
# Three findings survived testing, and none of them is return forecasting:
#
#   1. **Volatility is forecastable** where returns are not, and after 2022 the
#      alternative data is what makes the forecast work (OOS R2 +0.030 with it,
#      -0.063 without).
#   2. **Time-series momentum** is the one price signal with a positive
#      directional edge (+1.4% over the always-long base rate).
#   3. **Gold became a hedge for US Treasuries after 2022** - the safe-haven
#      coefficient flips from +0.299 to -0.306, ten times the change seen against
#      equities.
#
# The third is a PORTFOLIO fact, not a timing signal, and that matters: the
# Sharpe ratio of a single asset is bounded by that asset, but the Sharpe of a
# combination is not. Two assets that hedge each other beat either alone. This is
# the only mathematically honest route to a materially higher Sharpe, and it uses
# the project's most distinctive finding.
#
# ## What is tested, in increasing order of ambition
#
#   A. Gold buy-and-hold - the benchmark
#   B. Volatility-managed gold - finding 1
#   C. Volatility-managed gold + momentum overlay - findings 1 and 2
#   D. Gold + Treasuries risk-parity - finding 3
#   E. All three combined
#
# Everything is walk-forward and charged for turnover. No parameter is chosen by
# looking at the result.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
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
# --- Data ------------------------------------------------------------------------

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
gdf = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)
gold = weekly_gold_returns().reindex(signals.index)

tlt = yf.download("TLT", start="2004-01-01", progress=False, auto_adjust=True)
if isinstance(tlt.columns, pd.MultiIndex):
    tlt.columns = tlt.columns.get_level_values(0)
treasuries = np.log(tlt["Close"].resample("W-FRI").last()).diff().reindex(signals.index)

realised_vol = gold.rolling(VOL_WINDOW).std() * np.sqrt(WEEKS)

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
FEATURES = ([c for c in ["vol_now", "vol_lag4", "vol_lag13", "abs_ret"]]
            + [f"sig_{c}" for c in signal_cols] + ["gdf"])

print(f"Sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} weeks)")

# %%
# --- Walk-forward volatility forecast ----------------------------------------------

preds, dates, model = [], [], None
for i in range(MIN_TRAIN, len(data)):
    usable = i - VOL_WINDOW
    if usable < MIN_TRAIN // 2:
        continue
    if (i - MIN_TRAIN) % REFIT_EVERY == 0 or model is None:
        train = data.iloc[:usable]
        model = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=15,
                                      random_state=0, n_jobs=-1)
        model.fit(train[FEATURES].values, train["y"].values)
    preds.append(float(model.predict(data.iloc[[i]][FEATURES].values)[0]))
    dates.append(data.index[i])

vol_forecast = pd.Series(preds, index=pd.DatetimeIndex(dates, name="date")).clip(lower=0.02)
idx = vol_forecast.index

# Both legs are held in EXCESS of cash. This matters more here than anywhere else
# in the project: the risk-parity book is scaled by leverage, and TLT's own return
# over 2022-2024 was dominated by the rise in the very rate being ignored.
rf = risk_free_rate("W-FRI", WEEKS).reindex(signals.index).ffill()
rf_idx = rf.reindex(idx).fillna(0.0)
gold_r = (gold - rf).reindex(idx)
tsy_r = (treasuries - rf).reindex(idx)

# Treasury volatility, estimated the same causal way, for risk parity.
tsy_vol = (treasuries.rolling(13).std() * np.sqrt(WEEKS)).reindex(idx).clip(lower=0.02)
gold_vol_now = realised_vol.reindex(idx).clip(lower=0.02)

# Momentum: cumulative gold return over the past 52 weeks, known at each date.
momentum = (gold.rolling(52).sum()).reindex(idx)

# %%
# --- Strategies ---------------------------------------------------------------------


def net_returns(weights: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.Series:
    """Portfolio return net of turnover costs on every leg.

    Weights decided with information through Friday of week t are held over week
    t+1, hence the lag. Every weight here is built from trailing volatilities or
    momentum sums that contain week t's own return; pairing them with that same
    return would be look-ahead.
    """
    held = weights.shift(1)
    gross = (held * asset_returns).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    return gross - turnover * (COST_BPS / 10_000.0)


assets = pd.DataFrame({"gold": gold_r, "tsy": tsy_r}).dropna()
common = assets.index

# A. Buy and hold gold
w_a = pd.DataFrame({"gold": 1.0, "tsy": 0.0}, index=common)

# B. Volatility-managed gold
vol_scale = (TARGET_VOL / vol_forecast.reindex(common)).clip(upper=MAX_LEVERAGE)
w_b = pd.DataFrame({"gold": vol_scale, "tsy": 0.0}, index=common)

# C. Volatility-managed, switched off when 12-month momentum is negative.
mom_on = (momentum.reindex(common) > 0).astype(float)
w_c = pd.DataFrame({"gold": vol_scale * mom_on, "tsy": 0.0}, index=common)

# D. Gold + Treasuries at inverse-volatility weights (risk parity). Uses only
# trailing volatilities, so it is causal.
inv_gold = 1.0 / gold_vol_now.reindex(common)
inv_tsy = 1.0 / tsy_vol.reindex(common)
total_inv = inv_gold + inv_tsy
w_d = pd.DataFrame({"gold": inv_gold / total_inv, "tsy": inv_tsy / total_inv}, index=common)
# Scale the pair to the same volatility target as the single-asset versions.
pair_vol = (w_d * assets).sum(axis=1).rolling(13).std() * np.sqrt(WEEKS)
pair_scale = (TARGET_VOL / pair_vol.clip(lower=0.02)).clip(upper=MAX_LEVERAGE).fillna(1.0)
w_d = w_d.mul(pair_scale, axis=0)

# E. Risk parity, volatility-managed, momentum-gated on the gold leg.
w_e = w_d.copy()
w_e["gold"] = w_e["gold"] * mom_on

strategies = {
    "A_gold_buy_hold": net_returns(w_a, assets),
    "B_gold_vol_managed": net_returns(w_b, assets),
    "C_vol_plus_momentum": net_returns(w_c, assets),
    "D_gold_tsy_risk_parity": net_returns(w_d, assets),
    "E_all_combined": net_returns(w_e, assets),
}

# %%
# --- Performance -----------------------------------------------------------------


def performance(excess: pd.Series, label: str) -> dict:
    """Risk statistics on excess returns, growth statistics on total returns."""
    excess = excess.dropna()
    if len(excess) < 30:
        return {}
    total = excess + rf_idx.reindex(excess.index).fillna(0.0)
    years = len(excess) / WEEKS
    equity = np.exp(total.cumsum())
    return {
        "strategy": label, "n": len(excess),
        "total_return": float(np.exp(total.sum()) - 1),
        "cagr": float(np.exp(total.sum() / years) - 1),
        "volatility": float(excess.std() * np.sqrt(WEEKS)),
        "sharpe": float(excess.mean() / excess.std() * np.sqrt(WEEKS)) if excess.std() > 0 else np.nan,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
    }


rows = []
for period, mask in [("full", slice(None)),
                     ("pre-2022", slice(None, BREAK_DATE)),
                     ("post-2022", slice(BREAK_DATE, None))]:
    for label, series in strategies.items():
        stats = performance(series.loc[mask], label)
        if stats:
            stats["period"] = period
            rows.append(stats)

perf = pd.DataFrame(rows)[["period", "strategy", "n", "total_return", "cagr",
                           "volatility", "sharpe", "max_drawdown"]]
perf.to_csv(RESULTS_DIR / "combined_strategy_performance.csv", index=False)

print("\n=== COMBINED STRATEGIES (walk-forward, net of costs) ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = perf[perf["period"] == period]
    if block.empty:
        continue
    show = block.copy()
    for col in ["total_return", "cagr", "volatility", "max_drawdown"]:
        show[col] = (show[col] * 100).round(1).astype(str) + "%"
    show["sharpe"] = show["sharpe"].round(2)
    print(f"\n--- {period} ---")
    print(show[["strategy", "n", "total_return", "cagr", "volatility",
                "sharpe", "max_drawdown"]].to_string(index=False))

# %%
# --- Figure --------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))
colours = {"A_gold_buy_hold": "darkgoldenrod", "B_gold_vol_managed": "steelblue",
           "C_vol_plus_momentum": "seagreen", "D_gold_tsy_risk_parity": "purple",
           "E_all_combined": "crimson"}
for label, series in strategies.items():
    equity = np.exp((series + rf_idx).reindex(common).fillna(0).cumsum())
    ax.plot(equity.index, equity.values, label=label.replace("_", " "),
            color=colours.get(label), linewidth=1.6 if label == "E_all_combined" else 1.0)
ax.axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
ax.set_yscale("log")
ax.set_ylabel("Cumulative growth of 1 unit")
ax.set_title("Combining volatility timing, momentum and the gold/Treasury hedge")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "combined_strategy.png", dpi=150)

print(f"\nSaved: {RESULTS_DIR / 'combined_strategy_performance.csv'}")
print("\nNOTE: a higher Sharpe from combining two assets is diversification, not")
print("forecasting skill. Both should be reported for what they are.")
