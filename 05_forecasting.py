# %% [markdown]
# # 05 - Forecasting gold returns at matched horizons
#
# The question, stated as the client would:
#
#   > Does the alternative-data information add forecasting power **beyond** the
#   > traditional macro variables already known to drive gold - and if so, over
#   > what horizon?
#
# ## Why several horizons
#
# The signals are structurally slow. Central-bank purchases are quarterly, Swiss
# customs data monthly, ETF flows are a 13-week rolling measure. Asking a
# quarterly series to forecast next week is close to meaningless: the same value
# is simply repeated for thirteen weeks. So the model is run at 1, 4, 13 and 26
# weeks, and the horizon is treated as a result rather than an assumption.
#
# ## Three feature sets, to separate three different claims
#
#   1. `controls_only`        - traditional macro alone (the benchmark to beat)
#   2. `controls_plus_gdf`    - plus the composite index (does the INDEX help?)
#   3. `controls_plus_signals`- plus the raw signals (does aggregating into one
#      number LOSE information? 04 showed the signals are near-uncorrelated, so
#      compressing them into a single index may destroy what they carry)
#
# ## Design choices
#
#   * **Walk-forward, expanding window.** Trained only on data strictly before
#     the week being predicted.
#   * **Refit every 13 weeks.** Refitting a boosted model on every one of ~800
#     weeks is slow and pointless; parameters barely move. A real desk refits
#     periodically too.
#   * **Out-of-sample R² against the expanding historical mean**
#     (Campbell-Thompson), so a positive value means genuinely better than
#     "assume the average so far".
#
# ## Caveat that must be stated in the report
#
# Multi-week returns OVERLAP: the 26-week return starting this week shares 25
# weeks with the one starting next week. Overlapping observations are strongly
# autocorrelated, so the EFFECTIVE sample is far smaller than the row count and
# conventional significance tests overstate confidence. Out-of-sample R² and
# directional accuracy are still meaningful, but any t-statistic on overlapping
# data would need a Newey-West correction. Longer horizons are therefore
# reported with fewer effective observations, not more information.

# %%
from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV

from data_sources import (
    fetch_fed_tips_real_yield_10y,
    fetch_fred_series,
    weekly_gold_returns,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = "2022-02-24"
MIN_TRAIN_WEEKS = 156          # 3 years before the first forecast
MIN_SIGNAL_HISTORY = "2010-01-01"  # a signal must start by here to enter the model
REFIT_EVERY = 13               # refit quarterly
HORIZONS = [1, 4, 13, 26]      # weeks ahead
GDF_COLUMN = "gdf_ew"          # headline composite from 04 (never the in-sample PCA)

# %%
# --- Features -------------------------------------------------------------------

gdf = pd.read_csv(CLEAN_DIR / "gdf_index_weekly.csv", index_col="date", parse_dates=True)
raw_signals = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv", index_col="date", parse_dates=True)
weekly_index = gdf.index

real_yield = fetch_fed_tips_real_yield_10y().resample("W-FRI").last().reindex(weekly_index)
dollar = fetch_fred_series("DTWEXBGS").resample("W-FRI").last().reindex(weekly_index)

# Breakeven inflation comes from the same Federal Reserve curve file as the real
# yield. It is a TRADITIONAL control, not a GDF component: putting macro inside
# an "alternative data" index would undermine the premise of the project.
_resp = requests.get("https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
_lines = _resp.text.splitlines()
_hdr = next(i for i, line in enumerate(_lines) if line.startswith("Date,"))
_curve = pd.read_csv(StringIO("\n".join(_lines[_hdr:])))
_curve["Date"] = pd.to_datetime(_curve["Date"])
breakeven = (pd.to_numeric(_curve.set_index("Date")["BKEVEN10"], errors="coerce")
             .dropna().resample("W-FRI").last().reindex(weekly_index))

# Macro enters in CHANGES, not levels: levels are non-stationary and 02c showed
# that regressing a return on a level is exactly what produced the spurious
# result in the baseline.
features = pd.DataFrame({
    "d_real_yield": real_yield.diff(),
    "d_breakeven": breakeven.diff(),
    "d_dollar": np.log(dollar).diff(),
    "gdf": gdf[GDF_COLUMN],
})

# Only signals with a long history enter the model. Requiring every signal at
# once (complete-case) lets one late starter dominate: with cb_gold_china
# beginning in 2016, the modelling sample started in 2016 and, after the training
# warm-up, left ~19 INDEPENDENT 13-week observations. Any R² on that is noise -
# an earlier run produced a spurious +0.34 off two effective observations.
_starts = raw_signals.apply(lambda col: col.first_valid_index())
SIGNAL_COLS = [c for c in raw_signals.columns
               if _starts[c] is not None and _starts[c] <= pd.Timestamp(MIN_SIGNAL_HISTORY)]
_dropped = [c for c in raw_signals.columns if c not in SIGNAL_COLS]
if _dropped:
    print(f"Signals excluded (history starts after {MIN_SIGNAL_HISTORY}): "
          f"{ {c: str(_starts[c].date()) for c in _dropped} }")
for col in SIGNAL_COLS:
    features[f"sig_{col}"] = raw_signals[col].reindex(weekly_index)

CONTROLS = ["d_real_yield", "d_breakeven", "d_dollar"]
SIGNAL_FEATURES = [f"sig_{c}" for c in SIGNAL_COLS]

FEATURE_SETS = {
    "controls_only": CONTROLS,
    "controls_plus_gdf": CONTROLS + ["gdf"],
    "controls_plus_signals": CONTROLS + SIGNAL_FEATURES,
}

gold_ret = weekly_gold_returns().reindex(weekly_index)

print(f"Weekly grid: {weekly_index.min().date()} -> {weekly_index.max().date()}")
print(f"Controls          : {CONTROLS}")
print(f"Composite         : gdf ({GDF_COLUMN})")
print(f"Individual signals: {SIGNAL_FEATURES}")
print(f"Horizons tested   : {HORIZONS} weeks")

# %%
# --- Models ---------------------------------------------------------------------


def make_models() -> dict:
    """Deliberately conservative: with ~800 weekly observations and a low
    signal-to-noise ratio, deep trees would fit noise rather than structure."""
    models = {
        "ridge": RidgeCV(alphas=np.logspace(-3, 3, 13)),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=20, random_state=0, n_jobs=-1
        ),
    }
    try:
        from xgboost import XGBRegressor

        models["xgboost"] = XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=-1, verbosity=0,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"(xgboost unavailable, skipping: {exc})")
    return models


def walk_forward(df: pd.DataFrame, feature_cols: list[str], model_name: str) -> pd.Series:
    """Expanding-window one-step-ahead forecasts.

    The training set is cut at `i - horizon` rather than `i`: the target for week
    i - horizon is only observed at week i, so including later rows would train
    on outcomes not yet known. This is the subtle look-ahead that multi-week
    horizons introduce.
    """
    horizon = int(df.attrs.get("horizon", 1))
    preds, dates, model = [], [], None

    for i in range(MIN_TRAIN_WEEKS, len(df)):
        usable_end = i - horizon
        if usable_end < MIN_TRAIN_WEEKS // 2:
            continue
        if (i - MIN_TRAIN_WEEKS) % REFIT_EVERY == 0 or model is None:
            train = df.iloc[:usable_end]
            model = make_models()[model_name]
            model.fit(train[feature_cols].values, train["y"].values)
        preds.append(float(model.predict(df.iloc[[i]][feature_cols].values)[0]))
        dates.append(df.index[i])

    return pd.Series(preds, index=pd.DatetimeIndex(dates, name="date"), name=model_name)


def oos_r2(y_true: pd.Series, y_pred: pd.Series, y_naive: pd.Series) -> float:
    """Campbell-Thompson out-of-sample R²: positive beats the expanding mean."""
    return 1.0 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_naive) ** 2).sum()


# %%
# --- Run every horizon x feature set x model ------------------------------------

rows = []

for horizon in HORIZONS:
    # Cumulative log return over the NEXT `horizon` weeks.
    target = gold_ret.shift(-1).rolling(horizon).sum().shift(-(horizon - 1)).rename("y")

    data = features.join(target).dropna()
    data.attrs["horizon"] = horizon
    naive = data["y"].expanding().mean().shift(1)

    print(f"\n--- horizon {horizon}w: {len(data)} usable weeks ---")

    for model_name in make_models().keys():
        for set_name, cols in FEATURE_SETS.items():
            pred = walk_forward(data, cols, model_name)
            aligned = pd.DataFrame({"y": data["y"], "pred": pred, "naive": naive}).dropna()

            # Overlapping multi-week returns: fewer than ~30 INDEPENDENT
            # observations cannot support any inference, so skip rather than
            # print a number that invites over-reading.
            for period, sub in [("full", aligned),
                                ("pre-2022", aligned.loc[aligned.index < BREAK_DATE]),
                                ("post-2022", aligned.loc[aligned.index >= BREAK_DATE])]:
                if len(sub) < 30 or len(sub) / horizon < 25:
                    continue
                rows.append({
                    "horizon_w": horizon,
                    "model": model_name,
                    "features": set_name,
                    "period": period,
                    "n": len(sub),
                    "effective_n": int(len(sub) / horizon),   # overlap-adjusted
                    "oos_r2": oos_r2(sub["y"], sub["pred"], sub["naive"]),
                    "directional_accuracy": float((np.sign(sub["pred"]) == np.sign(sub["y"])).mean()),
                })
        print(f"    {model_name} done")

results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "forecasting_results.csv", index=False)

# %%
# --- The incremental test -------------------------------------------------------

pivot = results.pivot_table(index=["horizon_w", "model", "period"],
                            columns="features", values="oos_r2")
pivot["gdf_gain"] = pivot["controls_plus_gdf"] - pivot["controls_only"]
pivot["signals_gain"] = pivot["controls_plus_signals"] - pivot["controls_only"]
pivot.to_csv(RESULTS_DIR / "forecasting_incremental_value.csv")

print("\n=== INCREMENTAL VALUE (out-of-sample R² vs controls-only) ===")
print(pivot.round(4).to_string())

best = pivot.reset_index().sort_values("signals_gain", ascending=False).head(8)
print("\n=== Largest gains from the alternative data ===")
print(best[["horizon_w", "model", "period", "controls_only",
            "controls_plus_gdf", "controls_plus_signals", "gdf_gain", "signals_gain"]]
      .round(4).to_string(index=False))

print("\nPositive gain => the alternative data adds forecasting power beyond macro.")
print("Compare gdf_gain with signals_gain: if signals_gain is clearly larger, then")
print("compressing the signals into a single index destroys usable information.")
print("\nRemember: at horizon h the observations overlap, so effective_n ~ n/h.")
print(f"\nSaved: {RESULTS_DIR / 'forecasting_incremental_value.csv'}")
