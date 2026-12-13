# %% [markdown]
# # 07b - Monthly backtest, canonical momentum specification
#
# The weekly backtest (07) found no edge, and adding the literature's predictors
# made it worse. The likely reason is a frequency mismatch rather than a failure
# of the predictors themselves: published time-series momentum results
# (Moskowitz, Ooi and Pedersen and the commodity literature that follows) use a
# **12-month lookback rebalanced monthly**, not weekly. At weekly frequency the
# strategy turned over 14 times a year, paying 0.71% annually in costs to trade
# on what is mostly noise.
#
# This script therefore runs the same comparison at the frequency the literature
# actually validates:
#
#   * monthly rebalancing, so turnover falls by roughly four-fifths
#   * 1/3/6/12-month momentum, the canonical set
#   * the Erb-Harvey valuation gap, computed on an expanding monthly window
#   * the ADS business-conditions index
#
# Same three information sets as before, so the incremental question is
# unchanged: does alternative data add anything beyond what is already known?
#
# ## What would count as success
#
# Beating buy-and-hold on an asset that nearly tripled is a high bar: every month
# spent in cash is a month of foregone return. The honest test is therefore
# RISK-ADJUSTED - Sharpe and drawdown - not headline return. A strategy that
# earns two-thirds of the return with half the drawdown is a real result; one
# that simply lags on every measure is not.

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
    fetch_lbma_gold_pm,
    risk_free_rate,
)
from price_features import fetch_ads_index

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
MIN_TRAIN_MONTHS = 60          # 5 years before the first trade
REFIT_EVERY = 6                # refit twice a year
MOMENTUM_MONTHS = [1, 3, 6, 12]
COST_BPS = 5.0
MONTHS_PER_YEAR = 12.0

# %%
# --- Monthly panel ----------------------------------------------------------------

gold = fetch_lbma_gold_pm().resample("ME").last()
log_gold = np.log(gold)
monthly_return = log_gold.diff()

real_yield = fetch_fed_tips_real_yield_10y().resample("ME").last()
dollar = fetch_fred_series("DTWEXBGS").resample("ME").last()
cpi = fetch_fred_series("CPIAUCSL", "1960-01-01").resample("ME").last()

_resp = requests.get("https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
_lines = _resp.text.splitlines()
_hdr = next(i for i, line in enumerate(_lines) if line.startswith("Date,"))
_curve = pd.read_csv(StringIO("\n".join(_lines[_hdr:])))
_curve["Date"] = pd.to_datetime(_curve["Date"])
breakeven = (pd.to_numeric(_curve.set_index("Date")["BKEVEN10"], errors="coerce")
             .dropna().resample("ME").last())

index = monthly_return.dropna().index
features = pd.DataFrame(index=index)

# Traditional macro, in changes
features["d_real_yield"] = real_yield.reindex(index).diff()
features["d_breakeven"] = breakeven.reindex(index).diff()
features["d_dollar"] = np.log(dollar.reindex(index)).diff()

# Canonical time-series momentum
for months in MOMENTUM_MONTHS:
    features[f"px_mom_{months}m"] = (log_gold - log_gold.shift(months)).reindex(index)

# Realised volatility over the past year
features["px_vol_12m"] = monthly_return.rolling(12).std().reindex(index) * np.sqrt(12)

# Erb-Harvey valuation gap: log real gold price minus its EXPANDING mean, so the
# "golden constant" is only ever estimated from history available at the time.
real_gold = (gold / cpi.reindex(gold.index)).dropna()
log_real_gold = np.log(real_gold)
features["px_eh_gap"] = (log_real_gold - log_real_gold.expanding(min_periods=60).mean()).reindex(index)

# ADS business conditions, lagged one month for publication
try:
    ads = fetch_ads_index().resample("ME").last()
    features["px_ads"] = ads.reindex(index).shift(1)
    features["px_ads_chg_6m"] = ads.diff(6).reindex(index).shift(1)
except Exception as exc:  # noqa: BLE001
    print(f"(ADS unavailable: {exc})")

# Alternative-data signals, taken at month end
raw_signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
monthly_signals = raw_signals.resample("ME").last()
_starts = monthly_signals.apply(lambda col: col.first_valid_index())
SIGNAL_COLS = [c for c in monthly_signals.columns
               if _starts[c] is not None and _starts[c] <= pd.Timestamp("2010-01-01")]
for col in SIGNAL_COLS:
    features[f"sig_{col}"] = monthly_signals[col].reindex(index)

CONTROLS = ["d_real_yield", "d_breakeven", "d_dollar"]
PRICE = [c for c in features.columns if c.startswith("px_")]
SIGNALS = [f"sig_{c}" for c in SIGNAL_COLS]

data = features.join(monthly_return.shift(-1).rename("y")).dropna()

print(f"Monthly sample: {data.index.min().date()} -> {data.index.max().date()} ({len(data)} months)")
print(f"Controls: {CONTROLS}")
print(f"Price   : {PRICE}")
print(f"Signals : {SIGNALS}")

if len(data) < MIN_TRAIN_MONTHS + 36:
    raise SystemExit(f"Only {len(data)} months available; need at least {MIN_TRAIN_MONTHS + 36}.")

# %%
# --- Walk-forward -------------------------------------------------------------------


def walk_forward(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Expanding-window monthly forecasts, refit twice a year."""
    preds, dates, model = [], [], None
    for i in range(MIN_TRAIN_MONTHS, len(df)):
        if (i - MIN_TRAIN_MONTHS) % REFIT_EVERY == 0 or model is None:
            train = df.iloc[:i]
            model = RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=10,
                                          random_state=0, n_jobs=-1)
            model.fit(train[cols].values, train["y"].values)
        preds.append(float(model.predict(df.iloc[[i]][cols].values)[0]))
        dates.append(df.index[i])
    return pd.Series(preds, index=pd.DatetimeIndex(dates, name="date"))


print("\nWalk-forward...")
pred_macro = walk_forward(data, CONTROLS)
print("  macro done")
pred_price = walk_forward(data, CONTROLS + PRICE)
print("  momentum/valuation done")
pred_full = walk_forward(data, CONTROLS + PRICE + SIGNALS)
print("  full model done")

# A pure rules-based momentum rule, with no model at all: long when 12-month
# momentum is positive. This is the literature's actual specification, and it is
# the fairest test of whether momentum works here - free of any estimation noise.
pred_rule = data["px_mom_12m"].reindex(pred_macro.index)

# %%
# --- Backtest -------------------------------------------------------------------------

realised = data["y"]

# These strategies choose between gold and cash, so a month spent flat earns the
# Treasury bill rather than nothing. `realised` stays on total returns because it
# is the models' training target and the basis of the hit rates reported below.
rf_next = risk_free_rate("ME", MONTHS_PER_YEAR).reindex(index).ffill().shift(-1)
rf_next = rf_next.reindex(data.index).fillna(0.0)
realised_xs = (realised - rf_next).rename("y_excess")


def run(prediction: pd.Series) -> pd.DataFrame:
    position = (prediction > 0).astype(float)
    aligned = realised_xs.reindex(position.index)
    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * (COST_BPS / 10_000.0)
    return pd.DataFrame({"position": position, "net": position * aligned - cost})


books = {"erb_harvey": run(pred_macro), "momentum_valuation": run(pred_price),
         "full_with_altdata": run(pred_full), "momentum_rule_12m": run(pred_rule)}
common = books["full_with_altdata"].index
strategies = {"buy_and_hold": realised_xs.reindex(common)}
strategies.update({k: v["net"].reindex(common) for k, v in books.items()})


def performance(returns: pd.Series, label: str) -> dict:
    """Excess returns in; risk measured on them, growth on the total with cash."""
    if len(returns) < 6:
        return {}
    gross = returns + rf_next.reindex(returns.index).fillna(0.0)
    years = len(returns) / MONTHS_PER_YEAR
    equity = np.exp(gross.cumsum())
    return {
        "strategy": label, "n_months": len(returns),
        "total_return": float(np.exp(gross.sum()) - 1.0),
        "cagr": float(np.exp(gross.sum() / years) - 1.0),
        "volatility": float(returns.std() * np.sqrt(MONTHS_PER_YEAR)),
        "sharpe": float(returns.mean() / returns.std() * np.sqrt(MONTHS_PER_YEAR)) if returns.std() > 0 else np.nan,
        "max_drawdown": float((equity / equity.cummax() - 1.0).min()),
    }


rows = []
for period, idx in [("full", common),
                    ("pre-2022", common[common < BREAK_DATE]),
                    ("post-2022", common[common >= BREAK_DATE])]:
    for name, series in strategies.items():
        stats = performance(series.reindex(idx).dropna(), name)
        if stats:
            stats["period"] = period
            rows.append(stats)

results = pd.DataFrame(rows)[["period", "strategy", "n_months", "total_return", "cagr",
                              "volatility", "sharpe", "max_drawdown"]]
results.to_csv(RESULTS_DIR / "backtest_monthly_performance.csv", index=False)

print("\n=== MONTHLY PERFORMANCE ===")
for period in ["full", "pre-2022", "post-2022"]:
    block = results[results["period"] == period]
    if block.empty:
        continue
    show = block.copy()
    for col in ["total_return", "cagr", "volatility", "max_drawdown"]:
        show[col] = (show[col] * 100).round(1).astype(str) + "%"
    show["sharpe"] = show["sharpe"].round(2)
    print(f"\n--- {period} ---")
    print(show[["strategy", "n_months", "total_return", "cagr", "volatility",
                "sharpe", "max_drawdown"]].to_string(index=False))

# %%
# --- Turnover and hit rates --------------------------------------------------------------

print("\n=== TURNOVER AND EDGE ===")
base_rate = float((realised.reindex(common) > 0).mean())
print(f"Unconditional share of UP months: {base_rate:.1%}")
for name, book in books.items():
    turnover = float(book["position"].diff().abs().mean() * MONTHS_PER_YEAR)
    invested = float(book["position"].mean())
    truth = realised.reindex(book.index)
    hit = float(((book["position"] > 0) == (truth > 0)).mean())
    print(f"  {name:20s} invested {invested:5.1%} | turnover {turnover:4.1f}x/yr "
          f"| hit {hit:5.1%} (edge {hit - base_rate:+.1%})")

# %%
# --- Figure ---------------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))
for name, colour in [("buy_and_hold", "darkgoldenrod"), ("erb_harvey", "grey"),
                     ("momentum_rule_12m", "seagreen"), ("full_with_altdata", "steelblue")]:
    equity = np.exp((strategies[name] + rf_next).reindex(common).fillna(0).cumsum())
    ax.plot(equity.index, equity.values, label=name.replace("_", " "), color=colour,
            linewidth=1.5 if name == "full_with_altdata" else 1.1)
ax.axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1)
ax.set_yscale("log")
ax.set_ylabel("Cumulative growth of 1 unit")
ax.set_title("Monthly rebalanced backtest, net of costs (dashed = Feb-2022)")
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "backtest_monthly_equity.png", dpi=150)
print(f"\nSaved: {RESULTS_DIR / 'backtest_monthly_performance.csv'}")
print(f"Saved: {RESULTS_DIR / 'backtest_monthly_equity.png'}")
