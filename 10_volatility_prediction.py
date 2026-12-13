# %% [markdown]
# # 10 - Predicting volatility instead of returns
#
# Everything so far targets the conditional MEAN of gold returns, and finds
# nothing: 0 of 27 out-of-sample R-squareds positive, no strategy beating
# buy-and-hold. That is not a failure of the signals so much as a choice of
# target, and the literature says it is the wrong one.
#
# Moreira & Muir (2017, *Journal of Finance*) put it directly: average returns
# have a weak relationship with lagged realised volatility, whereas volatility
# has a strong one. Volatility is forecastable; returns are not. Their
# volatility-managed portfolios - take less risk when volatility is high - raise
# Sharpe ratios across the market, value, momentum and carry factors.
#
# ## What this script tests
#
#   1. **Is gold volatility forecastable at all?** Baseline: lagged realised
#      volatility, which is the standard hard-to-beat benchmark.
#   2. **Does the alternative data improve that forecast?** News volume is the
#      obvious candidate: attention spikes with turbulence, and it was the one
#      signal with a significant (negative) link to returns post-2022.
#   3. **Does volatility management pay after costs?** Scale exposure inversely
#      to forecast variance and compare with buy-and-hold.
#
# ## The honest caveat, built in
#
# Cederburg et al. (2020, *JFE*) show the Moreira-Muir gains largely vanish out
# of sample once estimation error and trading costs are counted. So everything
# here is walk-forward and charged for turnover; an in-sample result would be
# worthless.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV

from data_sources import risk_free_rate, weekly_gold_returns

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
VOL_WINDOW = 4            # weeks used to measure realised volatility
MIN_TRAIN = 156           # 3 years before the first forecast
REFIT_EVERY = 13
COST_BPS = 5.0
TARGET_VOL = 0.15         # 15% annualised, the scaling target
MAX_LEVERAGE = 1.5        # cap, so the strategy stays implementable
WEEKS = 52.0

# %%
# --- Data -----------------------------------------------------------------------

signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
gdf = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)
returns = weekly_gold_returns().reindex(signals.index)

# Realised volatility, annualised. The TARGET is the NEXT window's volatility;
# the PREDICTOR is the volatility already observed.
realised_vol = returns.rolling(VOL_WINDOW).std() * np.sqrt(WEEKS)
target_vol = realised_vol.shift(-VOL_WINDOW)

frame = pd.DataFrame({
    "vol_now": realised_vol,
    "vol_lag4": realised_vol.shift(4),
    "vol_lag13": realised_vol.shift(13),
    "abs_ret": returns.abs(),
    "y": target_vol,
})

# Only signals with a long history, as elsewhere in the project.
starts = signals.apply(lambda col: col.first_valid_index())
signal_cols = [c for c in signals.columns
               if starts[c] is not None and starts[c] <= pd.Timestamp("2010-01-01")]
for col in signal_cols:
    frame[f"sig_{col}"] = signals[col]
frame["gdf"] = gdf["gdf_ew"]

data = frame.dropna()
BASELINE = ["vol_now", "vol_lag4", "vol_lag13", "abs_ret"]
WITH_ALT = BASELINE + [f"sig_{c}" for c in signal_cols] + ["gdf"]

print(f"Sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} weeks)")
print(f"Mean realised vol: {data['vol_now'].mean():.1%} annualised")

# %%
# --- Walk-forward volatility forecasts --------------------------------------------


def walk_forward(df: pd.DataFrame, cols: list[str], model_name: str) -> pd.Series:
    """Expanding-window forecasts, refit quarterly.

    The training set stops VOL_WINDOW weeks before the scored date, because the
    target for a given week is only observed VOL_WINDOW weeks later. Training on
    rows whose outcome is not yet known would be look-ahead.
    """
    preds, dates, model = [], [], None
    for i in range(MIN_TRAIN, len(df)):
        usable = i - VOL_WINDOW
        if usable < MIN_TRAIN // 2:
            continue
        if (i - MIN_TRAIN) % REFIT_EVERY == 0 or model is None:
            train = df.iloc[:usable]
            model = (RidgeCV(alphas=np.logspace(-3, 3, 13)) if model_name == "ridge"
                     else RandomForestRegressor(n_estimators=300, max_depth=4,
                                                min_samples_leaf=15, random_state=0, n_jobs=-1))
            model.fit(train[cols].values, train["y"].values)
        preds.append(float(model.predict(df.iloc[[i]][cols].values)[0]))
        dates.append(df.index[i])
    return pd.Series(preds, index=pd.DatetimeIndex(dates, name="date"))


def oos_r2(truth: pd.Series, pred: pd.Series, naive: pd.Series) -> float:
    return 1.0 - ((truth - pred) ** 2).sum() / ((truth - naive) ** 2).sum()


print("\nForecasting volatility...")
forecasts, rows = {}, []
naive_bench = data["y"].expanding().mean().shift(1)

for model_name in ["ridge", "random_forest"]:
    for set_name, cols in [("baseline_vol_only", BASELINE), ("with_alt_data", WITH_ALT)]:
        pred = walk_forward(data, cols, model_name)
        forecasts[(model_name, set_name)] = pred
        aligned = pd.DataFrame({"y": data["y"], "p": pred, "n": naive_bench}).dropna()
        for period, sub in [("full", aligned),
                            ("pre-2022", aligned.loc[aligned.index < BREAK_DATE]),
                            ("post-2022", aligned.loc[aligned.index >= BREAK_DATE])]:
            if len(sub) < 30:
                continue
            rows.append({
                "model": model_name, "features": set_name, "period": period, "n": len(sub),
                "oos_r2": oos_r2(sub["y"], sub["p"], sub["n"]),
                "corr": float(sub["y"].corr(sub["p"])),
            })
        print(f"  {model_name} / {set_name} done")

vol_results = pd.DataFrame(rows)
vol_results.to_csv(RESULTS_DIR / "volatility_forecast_results.csv", index=False)

print("\n=== CAN GOLD VOLATILITY BE FORECAST? ===")
print("(out-of-sample R2 vs the expanding historical mean)\n")
print(vol_results.round(3).to_string(index=False))

# %%
# --- Volatility-managed strategy ---------------------------------------------------
# Position = target vol / forecast vol, capped. When the forecast says turbulence,
# hold less; when it says calm, hold more.

best_key = ("random_forest", "with_alt_data")
vol_forecast = forecasts[best_key].clip(lower=0.02)
position = (TARGET_VOL / vol_forecast).clip(upper=MAX_LEVERAGE)

# Weights apply to gold's EXCESS return over cash, so that the periods this
# strategy spends below full exposure earn the bill rate rather than nothing, and
# the periods above 1x pay to finance the leverage. Without this the post-2022
# results are flattered: the bill rate averaged 4.2% there against 0.5% before.
rf = risk_free_rate("W-FRI", WEEKS).reindex(returns.index).ffill()
excess_next = (returns - rf).reindex(position.index)
rf_idx = rf.reindex(position.index).fillna(0.0)

# The position decided with information through Friday of week t is held over week
# t+1 and earns THAT week's return, hence the lag. Multiplying by the same week's
# return would be look-ahead: the volatility forecast at t is built from a rolling
# standard deviation that already contains week t's own move, so a large move
# mechanically shrinks the position that is supposed to have suffered it.
held = position.shift(1)
turnover = held.diff().abs().fillna(held.abs())
managed = held * excess_next - turnover * (COST_BPS / 10_000.0)
buy_hold = excess_next


def performance(excess: pd.Series, label: str) -> dict:
    """Risk statistics on excess returns, growth statistics on total returns."""
    excess = excess.dropna()
    if len(excess) < 20:
        return {}
    total = excess + rf_idx.reindex(excess.index).fillna(0.0)
    years = len(excess) / WEEKS
    equity = np.exp(total.cumsum())
    return {
        "strategy": label, "n_weeks": len(excess),
        "total_return": float(np.exp(total.sum()) - 1),
        "cagr": float(np.exp(total.sum() / years) - 1),
        "volatility": float(excess.std() * np.sqrt(WEEKS)),
        "sharpe": float(excess.mean() / excess.std() * np.sqrt(WEEKS)) if excess.std() > 0 else np.nan,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
    }


perf_rows = []
for period, mask in [("full", slice(None)),
                     ("pre-2022", slice(None, BREAK_DATE)),
                     ("post-2022", slice(BREAK_DATE, None))]:
    for label, series in [("buy_and_hold", buy_hold), ("vol_managed", managed)]:
        stats = performance(series.loc[mask], label)
        if stats:
            stats["period"] = period
            perf_rows.append(stats)

perf = pd.DataFrame(perf_rows)[["period", "strategy", "n_weeks", "total_return", "cagr",
                                "volatility", "sharpe", "max_drawdown"]]
perf.to_csv(RESULTS_DIR / "volatility_managed_performance.csv", index=False)

print("\n=== VOLATILITY-MANAGED GOLD vs BUY-AND-HOLD (net of costs) ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = perf[perf["period"] == period]
    if block.empty:
        continue
    show = block.copy()
    for col in ["total_return", "cagr", "volatility", "max_drawdown"]:
        show[col] = (show[col] * 100).round(1).astype(str) + "%"
    show["sharpe"] = show["sharpe"].round(2)
    print(f"\n--- {period} ---")
    print(show[["strategy", "n_weeks", "total_return", "cagr", "volatility",
                "sharpe", "max_drawdown"]].to_string(index=False))

print(f"\nAverage exposure {position.mean():.2f}x, turnover "
      f"{position.diff().abs().mean() * WEEKS:.1f}x per year")

# %%
# --- Figure -----------------------------------------------------------------------

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for label, series, colour in [("buy and hold", buy_hold, "darkgoldenrod"),
                              ("volatility managed", managed, "steelblue")]:
    total = (series + rf_idx).reindex(position.index).fillna(0)
    equity = np.exp(total.cumsum())
    axes[0].plot(equity.index, equity.values, label=label, color=colour)
axes[0].set_yscale("log")
axes[0].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
axes[0].set_ylabel("Cumulative growth")
axes[0].set_title("Volatility-managed gold, net of costs")
axes[0].legend(fontsize=9)

axes[1].plot(position.index, position.values, color="steelblue", linewidth=0.8)
axes[1].axhline(1.0, color="grey", linestyle=":", linewidth=1)
axes[1].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
axes[1].set_ylabel("Exposure (x)")
axes[1].set_xlabel("Date")

fig.tight_layout()
fig.savefig(RESULTS_DIR / "volatility_managed.png", dpi=150)
print(f"\nSaved: {RESULTS_DIR / 'volatility_managed_performance.csv'}")
print(f"Saved: {RESULTS_DIR / 'volatility_managed.png'}")
