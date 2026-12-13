# %% [markdown]
# # 20 - Do few good signals beat many noisy ones?
#
# A composite that averages fifteen signals gives every one of them equal weight,
# including the ones carrying nothing. If most are noise, the average is mostly
# noise, and the two or three that do carry information are diluted to
# invisibility. That is a real and testable objection to how the GDF was built.
#
# ## The trap, and the only honest way around it
#
# By this point roughly 400 hypothesis tests have been run across this project. I
# know which signals scored well in them. Picking the "good" ones on that basis
# and then reporting how a slim composite performs would be pure data snooping -
# the selection would already contain the answer, and no amount of walk-forward
# machinery downstream would repair it.
#
# So selection here is confined to a **selection window that ends in 2015**, and
# the composite it produces is then evaluated on **2016-2026, which the selection
# never sees**. The evaluation window contains the entire post-2022 regime. If the
# slim composite wins there, it won because the selection generalised, not because
# it was told the answer.
#
# ## What is compared
#
#   1. **All signals** - the GDF as built, equal-weighted over everything.
#   2. **Top-3 by selection-window performance** - the slim composite.
#   3. **Top-1** - the single strongest signal, the simplest possible model.
#   4. **A priori only** - signals whose economic case was stated before any test,
#      selected on theory rather than on any statistic.
#
# Every model is refit from scratch at each step; nothing is updated incrementally,
# and nothing is standardised on statistics the model has not yet earned the right
# to see.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf

from data_sources import fetch_lbma_gold_pm

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SELECTION_END = pd.Timestamp("2015-12-31")   # selection sees nothing after this
BREAK_DATE = pd.Timestamp("2022-02-28")
MIN_TRAIN = 48
COST_BPS = 10.0
MONTHS = 12.0
TOP_K = 3

# %%
# --- Targets -------------------------------------------------------------------------

gold_m = np.log(fetch_lbma_gold_pm().resample("ME").last()).diff()
slv = yf.download("SLV", start="2005-01-01", progress=False, auto_adjust=True)
if isinstance(slv.columns, pd.MultiIndex):
    slv.columns = slv.columns.get_level_values(0)
silver_m = np.log(slv["Close"].resample("ME").last()).diff()

TARGETS = {
    "gold": gold_m.dropna(),
    "gold_minus_silver": (gold_m - silver_m).dropna(),
}

# %%
# --- Signals, publication dated ---------------------------------------------------

SIGNS = {"gpr": +1, "etf_flow_divergence": -1, "swap_spread": +1,
         "cftc_positioning": +1, "cb_gold_buying": +1, "cb_gold_china": +1,
         "cb_gold_india": +1, "tic_china": -1, "tic_india": -1,
         "cofer_usd_share_chg": -1, "news_volume": +1, "news_sentiment": -1,
         "swiss_east_share": +1, "sge_lbma_premium": +1, "india_demand_season": +1}

# Stated on economic grounds before any test was run: official accumulation,
# de-dollarisation, and the absence of Western investor participation.
A_PRIORI = ["cb_gold_buying", "cofer_usd_share_chg", "etf_flow_divergence"]

signals_w = pd.read_csv(CLEAN_DIR / "gdf_signals_weekly.csv",
                        index_col="date", parse_dates=True)
SIG = signals_w.resample("ME").last()
ALL_SIGNALS = [c for c in SIG.columns if c in SIGNS]

centre = SIG[ALL_SIGNALS].expanding(min_periods=24).median()
scale = (SIG[ALL_SIGNALS] - centre).abs().expanding(min_periods=24).median() * 1.4826
Z = ((SIG[ALL_SIGNALS] - centre) / scale.replace(0, np.nan)).clip(-4, 4)
Z = Z.apply(lambda c: c * SIGNS[c.name])

print(f"Signals available: {len(ALL_SIGNALS)}")
print(f"Selection window ends {SELECTION_END.date()}; "
      f"evaluation runs {SELECTION_END.date()} -> {Z.index.max().date()}")

# %%
# --- Selection, on the early window only --------------------------------------------


def select_signals(target: pd.Series, k: int) -> list[str]:
    """Rank by t-statistic on the SELECTION WINDOW alone, keeping only signals
    whose estimated sign agrees with the a priori sign already applied above.
    A signal that predicts with the wrong sign is not a discovery on this sample
    size; it is noise that happened to line up."""
    y = target.shift(-1)
    scores = []
    for col in ALL_SIGNALS:
        df = pd.DataFrame({"y": y, "x": Z[col]}).dropna()
        df = df.loc[df.index <= SELECTION_END]
        if len(df) < 60 or df["x"].std() == 0:
            continue
        m = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(cov_type="HAC",
                                                          cov_kwds={"maxlags": 6})
        if m.params["x"] <= 0:          # wrong sign -> discard
            continue
        scores.append((col, float(m.tvalues["x"]), len(df)))
    scores.sort(key=lambda r: -r[1])
    return scores[:k], [s[0] for s in scores[:k]]


# %%
# --- Evaluation ---------------------------------------------------------------------


def walk_forward(target: pd.Series, cols: list[str]) -> pd.Series:
    """Expanding-window OLS on the composite of `cols`, refit from scratch every
    step, evaluated only after SELECTION_END."""
    if not cols:
        return pd.Series(dtype=float)
    comp = Z[cols].mean(axis=1, skipna=True).rename("composite")
    frame = pd.DataFrame({"y": target.shift(-1), "x": comp}).dropna()
    preds, dates = [], []
    for i in range(MIN_TRAIN, len(frame)):
        if frame.index[i] <= SELECTION_END:
            continue
        train = frame.iloc[:i]
        m = sm.OLS(train["y"], sm.add_constant(train[["x"]])).fit()
        row = sm.add_constant(frame[["x"]], has_constant="add").iloc[[i]]
        preds.append(float(m.predict(row).iloc[0]))
        dates.append(frame.index[i])
    return pd.Series(preds, index=pd.DatetimeIndex(dates, name="date"))


def evaluate(target: pd.Series, cols: list[str], label: str) -> list[dict]:
    pred = walk_forward(target, cols)
    if pred.empty:
        return []
    realised = target.shift(-1).reindex(pred.index)
    comp = Z[cols].mean(axis=1, skipna=True).reindex(pred.index)
    naive = realised.expanding().mean().shift(1)

    pos = comp.clip(-1.5, 1.5).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    net = (pos * realised - turn * (COST_BPS / 10_000.0)).dropna()

    rows = []
    for period, sl in [("2016-2026", slice(None)), ("post-2022", slice(BREAK_DATE, None))]:
        r, p, n = realised.loc[sl], pred.loc[sl], naive.loc[sl]
        d = pd.DataFrame({"r": r, "p": p, "n": n}).dropna()
        s = net.loc[sl].dropna()
        if len(d) < 24 or len(s) < 24:
            continue
        rows.append({
            "target": target.name, "spec": label, "n_signals": len(cols),
            "period": period, "n": len(d),
            "oos_r2": float(1 - ((d["r"] - d["p"]) ** 2).sum() / ((d["r"] - d["n"]) ** 2).sum()),
            "sharpe": float(s.mean() / s.std() * np.sqrt(MONTHS)) if s.std() > 0 else np.nan,
            "hit_rate": float((np.sign(d["p"]) == np.sign(d["r"])).mean()),
        })
    return rows


results = []
for tname, target in TARGETS.items():
    target = target.rename(tname)
    scored, top_k = select_signals(target, TOP_K)
    top_1 = top_k[:1]
    print(f"\n=== TARGET: {tname} ===")
    print(f"  Selected on data to {SELECTION_END.date()} only:")
    for col, t, n in scored:
        print(f"    {col:22s} t={t:+.2f}  (n={n})")
    if not scored:
        print("    none passed the sign filter")

    for label, cols in [("all_signals", ALL_SIGNALS), (f"top_{TOP_K}", top_k),
                        ("top_1", top_1), ("a_priori_3", A_PRIORI)]:
        results.extend(evaluate(target, cols, label))

res = pd.DataFrame(results)
res.to_csv(RESULTS_DIR / "signal_selection_oos.csv", index=False)

print("\n=== OUT-OF-SAMPLE, 2016-2026 (selection never saw this) ===")
for tname in TARGETS:
    block = res[res["target"] == tname]
    if block.empty:
        continue
    print(f"\n--- target: {tname} ---")
    print(block[["period", "spec", "n_signals", "n", "oos_r2", "sharpe", "hit_rate"]]
          .round(4).to_string(index=False))

print("""
HOW TO READ THIS
  The comparison that matters is top_3 against all_signals, on the same target and
  period. If the slim composite wins, diluting good signals with noisy ones was
  costing real information. If neither is positive, the question of how to weight
  them is moot - there was nothing to dilute.
  a_priori_3 is the fairest of all: those three were named on economic grounds
  before any statistic was computed, so no selection effect can flatter them.
""")
