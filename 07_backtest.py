# %% [markdown]
# # 07 - Walk-forward trading backtest
#
# The project's headline promise: turn the alternative-data signals into a
# systematic strategy on XAU/USD and compare it against the traditional
# Erb-Harvey model and simple buy-and-hold.
#
# ## What is compared
#
#   1. **Buy and hold** - own gold, always. The benchmark that actually matters:
#      any strategy that cannot beat it is not worth running.
#   2. **Erb-Harvey baseline** - position from a walk-forward regression of gold
#      returns on the traditional drivers (real yield, breakeven, dollar).
#   3. **GDF strategy** - position from a walk-forward model using the
#      alternative-data signals as well.
#
# All three are run on identical dates, with identical costs, so the comparison
# is like-for-like.
#
# ## Honesty rules built into this backtest
#
#   * **Nothing is fitted on data it then trades.** Every model is refit on an
#     expanding window and only ever predicts the week after its training data.
#   * **Transaction costs are charged.** A signal that flips weekly can look
#     brilliant gross and lose money net. Costs are applied to turnover.
#   * **Directional accuracy is judged against the right benchmark.** Gold drifts
#     upward, so "always long" already scores well above 50%. The unconditional
#     frequency of up weeks is reported alongside, because beating 50% means
#     nothing on a rising asset.
#   * **Post-2022 is shown separately.** Gold roughly doubled after 2022; any
#     long-biased strategy looks good in that window regardless of skill, so the
#     sub-period split is essential rather than decorative.

# %%
from __future__ import annotations

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor

from data_sources import (
    fetch_fed_tips_real_yield_10y,
    fetch_fred_series,
    risk_free_rate,
    weekly_gold_returns,
)
from price_features import build_price_features

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
MIN_TRAIN_WEEKS = 156          # 3 years before the first trade
REFIT_EVERY = 13               # refit quarterly
MIN_SIGNAL_HISTORY = "2010-01-01"
COST_BPS = 5.0                 # 5 basis points per unit of turnover, each way
WEEKS_PER_YEAR = 52.0

# %%
# --- Build the feature panel -----------------------------------------------------

gdf = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)
raw_signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
weekly_index = gdf.index

real_yield = fetch_fed_tips_real_yield_10y().resample("W-FRI").last().reindex(weekly_index)
dollar = fetch_fred_series("DTWEXBGS").resample("W-FRI").last().reindex(weekly_index)

_resp = requests.get("https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
_lines = _resp.text.splitlines()
_hdr = next(i for i, line in enumerate(_lines) if line.startswith("Date,"))
_curve = pd.read_csv(StringIO("\n".join(_lines[_hdr:])))
_curve["Date"] = pd.to_datetime(_curve["Date"])
breakeven = (pd.to_numeric(_curve.set_index("Date")["BKEVEN10"], errors="coerce")
             .dropna().resample("W-FRI").last().reindex(weekly_index))

features = pd.DataFrame({
    "d_real_yield": real_yield.diff(),
    "d_breakeven": breakeven.diff(),
    "d_dollar": np.log(dollar).diff(),
})

_starts = raw_signals.apply(lambda col: col.first_valid_index())
SIGNAL_COLS = [c for c in raw_signals.columns
               if _starts[c] is not None and _starts[c] <= pd.Timestamp(MIN_SIGNAL_HISTORY)]
for col in SIGNAL_COLS:
    features[f"sig_{col}"] = raw_signals[col].reindex(weekly_index)

# The literature's known gold predictors: time-series momentum, realised
# volatility, the Erb-Harvey valuation gap and the ADS business-conditions index.
# These form a HARD benchmark. Testing alternative data against traditional macro
# alone would flatter it, because macro barely predicts gold at all.
price = build_price_features(weekly_index)
for col in price.columns:
    features[f"px_{col}"] = price[col]

CONTROLS = ["d_real_yield", "d_breakeven", "d_dollar"]
PRICE_FEATURES = [f"px_{c}" for c in price.columns]
SIGNALS = [f"sig_{c}" for c in SIGNAL_COLS]

gold_ret = weekly_gold_returns().reindex(weekly_index)
data = features.join(gold_ret.shift(-1).rename("y")).dropna()

print(f"Backtest sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} weeks)")
print(f"Traditional controls: {CONTROLS}")
print(f"Price / valuation   : {PRICE_FEATURES}")
print(f"Alternative signals : {SIGNALS}")

# %%
# --- Walk-forward signal generation ----------------------------------------------


def walk_forward_predictions(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Expanding-window forecasts of next week's return, refit quarterly.

    Random Forest is used for both strategies so the ONLY difference between them
    is the information set. If the alternative data adds nothing, that shows up
    directly rather than being confounded by a change of model.
    """
    preds, dates, model = [], [], None
    for i in range(MIN_TRAIN_WEEKS, len(df)):
        if (i - MIN_TRAIN_WEEKS) % REFIT_EVERY == 0 or model is None:
            train = df.iloc[:i]
            model = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=20,
                                          random_state=0, n_jobs=-1)
            model.fit(train[cols].values, train["y"].values)
        preds.append(float(model.predict(df.iloc[[i]][cols].values)[0]))
        dates.append(df.index[i])
    return pd.Series(preds, index=pd.DatetimeIndex(dates, name="date"))


print("\nGenerating walk-forward signals...")
pred_baseline = walk_forward_predictions(data, CONTROLS)
print("  Erb-Harvey baseline done")
pred_momentum = walk_forward_predictions(data, CONTROLS + PRICE_FEATURES)
print("  momentum/valuation benchmark done")
pred_gdf = walk_forward_predictions(data, CONTROLS + PRICE_FEATURES + SIGNALS)
print("  full model (adds alternative data) done")

# %%
# --- Positions and net returns ----------------------------------------------------


def backtest(prediction: pd.Series, realised: pd.Series, mode: str = "long_flat") -> pd.DataFrame:
    """Translate forecasts into positions and charge costs on turnover.

    long_flat  : hold gold when the forecast is positive, otherwise hold cash.
                 Realistic for a long-only mandate and cannot be short-squeezed.
    long_short : +1 / -1. Higher potential, but shorting gold carries borrow and
                 margin costs this simple model does not capture.
    """
    position = (prediction > 0).astype(float) if mode == "long_flat" else np.sign(prediction).replace(0, 1.0)
    position = position.reindex(realised.index).dropna()
    aligned = realised.reindex(position.index)

    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * (COST_BPS / 10_000.0)
    net = position * aligned - cost

    return pd.DataFrame({"position": position, "gross": position * aligned,
                         "cost": cost, "net": net})


def performance(returns: pd.Series, label: str) -> dict:
    """Excess log returns in, standard performance statistics out.

    Risk is measured on the return above cash, growth on the total an investor
    actually banks, so the bill rate is added back for the level statistics.
    """
    if len(returns) < 10:
        return {}
    gross = returns + rf_next.reindex(returns.index).fillna(0.0)
    total = float(np.exp(gross.sum()) - 1.0)
    years = len(returns) / WEEKS_PER_YEAR
    cagr = float(np.exp(gross.sum() / years) - 1.0)
    vol = float(returns.std() * np.sqrt(WEEKS_PER_YEAR))
    sharpe = float(returns.mean() / returns.std() * np.sqrt(WEEKS_PER_YEAR)) if returns.std() > 0 else np.nan
    equity = np.exp(gross.cumsum())
    drawdown = float((equity / equity.cummax() - 1.0).min())
    return {"strategy": label, "n_weeks": len(returns), "total_return": total,
            "cagr": cagr, "volatility": vol, "sharpe": sharpe, "max_drawdown": drawdown}


realised = data["y"]   # next-week return, aligned to the week the decision is made

# The decision these strategies make is gold OR cash, so the P&L must be measured
# against cash: a week spent flat earns the Treasury bill, not zero. `realised`
# stays on total returns because that is what the models were trained to predict,
# and the hit rates below should be judged on the same target.
rf_next = risk_free_rate("W-FRI", WEEKS_PER_YEAR).reindex(weekly_index).ffill().shift(-1)
rf_next = rf_next.reindex(data.index).fillna(0.0)
realised_xs = (realised - rf_next).rename("y_excess")

bt_baseline = backtest(pred_baseline, realised_xs)
bt_momentum = backtest(pred_momentum, realised_xs)
bt_gdf = backtest(pred_gdf, realised_xs)
common = bt_gdf.index.intersection(bt_baseline.index).intersection(bt_momentum.index)
buy_hold = realised_xs.reindex(common)

strategies = {
    "buy_and_hold": buy_hold,
    "erb_harvey": bt_baseline["net"].reindex(common),
    "momentum_valuation": bt_momentum["net"].reindex(common),
    "full_with_altdata": bt_gdf["net"].reindex(common),
    "full_with_altdata_gross": bt_gdf["gross"].reindex(common),
}

# %%
# --- Results ----------------------------------------------------------------------

rows = []
for period, mask in [("full", slice(None)),
                     ("pre-2022", common < BREAK_DATE),
                     ("post-2022", common >= BREAK_DATE)]:
    idx = common[mask] if not isinstance(mask, slice) else common
    for name, series in strategies.items():
        stats = performance(series.reindex(idx).dropna(), name)
        if stats:
            stats["period"] = period
            rows.append(stats)

results = pd.DataFrame(rows)[
    ["period", "strategy", "n_weeks", "total_return", "cagr", "volatility", "sharpe", "max_drawdown"]
]
results.to_csv(RESULTS_DIR / "backtest_performance.csv", index=False)

print("\n=== PERFORMANCE ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = results[results["period"] == period]
    if block.empty:
        continue
    print(f"\n--- {period} ---")
    show = block.copy()
    for col in ["total_return", "cagr", "volatility", "max_drawdown"]:
        show[col] = (show[col] * 100).round(1).astype(str) + "%"
    show["sharpe"] = show["sharpe"].round(2)
    print(show[["strategy", "n_weeks", "total_return", "cagr", "volatility",
                "sharpe", "max_drawdown"]].to_string(index=False))

# %%
# --- Directional accuracy, against the RIGHT benchmark -----------------------------
# On an asset that drifts upward, "always long" beats a coin flip automatically.
# The honest benchmark is the unconditional share of positive weeks.

print("\n=== DIRECTIONAL ACCURACY ===")
for period, idx in [("full", common),
                    ("pre-2022", common[common < BREAK_DATE]),
                    ("post-2022", common[common >= BREAK_DATE])]:
    truth = realised.reindex(idx).dropna()
    if len(truth) < 20:
        continue
    base_rate = float((truth > 0).mean())
    print(f"\n{period}: {len(truth)} weeks | unconditional share of UP weeks = {base_rate:.1%}")
    for name, pred in [("erb_harvey", pred_baseline),
                       ("momentum_valuation", pred_momentum),
                       ("full_with_altdata", pred_gdf)]:
        p = pred.reindex(truth.index).dropna()
        hit = float((np.sign(p) == np.sign(truth.reindex(p.index))).mean())
        edge = hit - base_rate
        print(f"   {name:14s} hit rate {hit:.1%}  (edge vs always-long: {edge:+.1%})")

# %%
# --- Equity curves ------------------------------------------------------------------

fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

for name, colour in [("buy_and_hold", "darkgoldenrod"),
                     ("erb_harvey", "grey"),
                     ("momentum_valuation", "seagreen"),
                     ("full_with_altdata", "steelblue")]:
    equity = np.exp((strategies[name] + rf_next).reindex(common).fillna(0).cumsum())
    axes[0].plot(equity.index, equity.values, label=name.replace("_", " "), color=colour,
                 linewidth=1.4 if name == "full_with_altdata" else 1.0)
axes[0].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
axes[0].set_ylabel("Cumulative growth of 1 unit")
axes[0].set_title("Walk-forward backtest, net of costs (dashed line = Feb-2022)")
axes[0].legend(loc="upper left", fontsize=9)
axes[0].set_yscale("log")

axes[1].plot(bt_gdf.index, bt_gdf["position"], color="steelblue", linewidth=0.8)
axes[1].set_ylabel("Full-model position (1 = long, 0 = cash)")
axes[1].set_xlabel("Date")
axes[1].axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "backtest_equity_curves.png", dpi=150)

turnover_pa = float(bt_gdf["position"].diff().abs().mean() * WEEKS_PER_YEAR)
print(f"\nFull model: average time invested {bt_gdf['position'].mean():.1%}, "
      f"turnover {turnover_pa:.1f}x per year, "
      f"annual cost drag {turnover_pa * COST_BPS / 10_000:.2%}")
print(f"\nSaved: {RESULTS_DIR / 'backtest_performance.csv'}")
print(f"Saved: {RESULTS_DIR / 'backtest_equity_curves.png'}")
