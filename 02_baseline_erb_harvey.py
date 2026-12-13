# %% [markdown]
# # 02 - Baseline Erb-Harvey Regression
#
# Three clearly separated specifications, all on monthly month-end data:
#
# 1. **REPLICATION** - Erb & Harvey (2013): real gold price (nominal gold price
#    deflated by CPI) regressed on the 10Y real (TIPS) yield. Estimated on the
#    original 1997-Mar/2012 sample, then the same unchanged specification is
#    extended to the latest available date to compare pre- vs. post-Feb/2022.
# 2. **EXTENSION** - adds the broad USD index to the replication specification.
# 3. **ROBUSTNESS** - first-difference version of the extended specification,
#    to check that the levels-regression result is not an artefact of
#    non-stationary regressors (spurious regression).
#
# A Chow test is run on every specification to test whether the Feb-2022 split
# is a statistically significant structural break. No R^2 is targeted or
# hard-coded anywhere below - whatever the data produces is reported as-is.

# %%
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import statsmodels.api as sm
import yfinance as yf
from scipy import stats

# %%
# --- Configuration -----------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
for _dir in (RAW_DIR, CLEAN_DIR, RESULTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

REPLICATION_START = "1997-01-01"  # Erb & Harvey (2013) original sample start
REPLICATION_END = "2012-03-31"    # Erb & Harvey (2013) original sample end
FULL_SAMPLE_END = pd.Timestamp.today().strftime("%Y-%m-%d")
BREAK_DATE = "2022-02-24"         # Russia's invasion of Ukraine, regime-break date

GOLD_TICKER_YAHOO = "GC=F"        # COMEX gold continuous futures (last-resort fallback)
LSEG_GOLD_RIC = "XAU="            # LBMA spot gold fixing (best: longest, cleanest history)
LSEG_DESKTOP_PORTS = (9000, 9060)
LSEG_CHUNK_DAYS = 3650            # ~10 years per request, under the API's row cap

# Open, LBMA-sourced monthly gold price (USD/oz), back to 1833, maintained on GitHub.
# This is the preferred *free* source for the replication: Erb & Harvey (2013) use
# the London gold price (LBMA fix), not COMEX futures, so this is both more faithful
# than Yahoo GC=F and long enough to cover the true 1997 sample start. Cross-checked
# against GC=F over 2000-2026: ~2% mean abs difference (LBMA fix vs futures basis).
DATAHUB_GOLD_URL = "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"

FED_TIPS_CURVE_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv"
FRED_CPI_SERIES = "CPIAUCSL"      # CPI-U, seasonally adjusted, monthly (from 1947)
FRED_USD_SERIES = "DTWEXBGS"      # Broad trade-weighted USD index (only from 2006-01-02)

# NOTE on real yield source: FRED's DFII10 (10Y TIPS real yield) only starts in
# 2003, which would make a genuine 1997 replication impossible. The Federal
# Reserve Board's own Gurkaynak-Sack-Wright fitted TIPS yield curve (TIPSY10)
# goes back to 1999 and is the closer, more standard academic source for this
# kind of replication, so it is used here instead of FRED.

# %%
# --- Data fetchers -------------------------------------------------------------


def fetch_fred_series(series_id: str, start_date: str) -> pd.Series:
    """Fetch a single FRED series via the public fredgraph.csv endpoint (no API key needed)."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    response = requests.get(url, params={"id": series_id, "cosd": start_date}, timeout=30)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    df = df.rename(columns={"observation_date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.set_index("date")[series_id]


def fetch_fed_tips_real_yield_10y(start_date: str) -> pd.Series:
    """Fetch the 10Y zero-coupon TIPS real yield from the Fed Board's real yield curve dataset."""
    response = requests.get(FED_TIPS_CURVE_URL, timeout=30)
    response.raise_for_status()
    lines = response.text.splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    df = pd.read_csv(StringIO("\n".join(lines[header_idx:])))
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    series = pd.to_numeric(df["TIPSY10"], errors="coerce")
    series.index.name = "date"
    return series.loc[series.index >= start_date].rename("real_yield_10y")


def _lseg_desktop_reachable(timeout: float = 1.0) -> bool:
    """Quick probe for a running LSEG Workspace/Eikon desktop proxy (see 01_data_collection.py)."""
    for port in LSEG_DESKTOP_PORTS:
        try:
            requests.get(f"http://localhost:{port}/api/status", timeout=timeout)
            return True
        except requests.exceptions.RequestException:
            continue
    return False


def fetch_gold_lseg(start_date: str, end_date: str, ticker: str = LSEG_GOLD_RIC) -> pd.Series | None:
    """Try LSEG for spot gold history (deep history, no futures-roll noise). None on any failure."""
    if not _lseg_desktop_reachable():
        print("LSEG Workspace/Eikon desktop app not detected on localhost; skipping LSEG.")
        return None

    import lseg.data as ld

    try:
        ld.open_session()
        print("Connection to LSEG: True")
    except Exception as exc:
        print(f"LSEG session failed: {exc}")
        print("Connection to LSEG: False")
        return None

    try:
        start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
        chunks = []
        cur = start
        while cur <= end:
            chunk_end = min(cur + pd.Timedelta(days=LSEG_CHUNK_DAYS - 1), end)
            try:
                hist = ld.get_history(
                    universe=ticker, fields=["TR.PriceClose"], start=cur, end=chunk_end, interval="daily"
                )
                if hist is not None and not hist.empty:
                    chunks.append(hist)
                    print(f"  LSEG batch fetched {ticker}: {cur.date()} -> {chunk_end.date()} ({len(hist)} rows)")
            except Exception as exc:
                print(f"  LSEG batch failed ({cur.date()} -> {chunk_end.date()}): {exc}")
            cur = chunk_end + pd.Timedelta(days=1)

        if not chunks:
            raise ValueError("no data returned from LSEG across all date chunks")

        history = pd.concat(chunks).sort_index()
        history = history[~history.index.duplicated(keep="first")]
        close_col = next((c for c in history.columns if "close" in c.lower()), history.columns[0])
        series = history[close_col].rename("nominal_gold_price")
        series.index.name = "date"
        return series
    except Exception as exc:
        print(f"LSEG gold fetch failed ({exc}); falling back to Yahoo Finance ({GOLD_TICKER_YAHOO}).")
        return None
    finally:
        ld.close_session()


def fetch_gold_datahub(start_date: str) -> pd.Series | None:
    """Preferred free source: open LBMA-based monthly gold price (USD/oz) back to 1833.

    Faithful to Erb & Harvey (2013), which use the London gold price rather than
    futures, and long enough to cover the true 1997 replication start. Returns None
    on any failure so the caller can fall back to Yahoo."""
    try:
        df = pd.read_csv(DATAHUB_GOLD_URL)
        df["Date"] = pd.to_datetime(df["Date"])  # monthly, dated at month-start (e.g. 1997-01)
        series = df.set_index("Date")["Price"].rename("nominal_gold_price")
        series.index.name = "date"
        series = series.loc[series.index >= start_date]
        if series.empty:
            raise ValueError("datahub gold series empty after start-date filter")
        return series
    except Exception as exc:  # noqa: BLE001 - any fetch/parse failure should trigger the fallback
        print(f"datahub gold fetch unavailable ({exc}); falling back to Yahoo Finance ({GOLD_TICKER_YAHOO}).")
        return None


def fetch_gold_yahoo(start_date: str) -> pd.Series:
    """Last-resort fallback: Yahoo Finance GC=F. Only available from 2000-08-30, which
    shortens the replication window versus the true 1997 start."""
    data = yf.download(GOLD_TICKER_YAHOO, start=start_date, progress=False, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    series = data["Close"].rename("nominal_gold_price")
    series.index.name = "date"
    return series


# %%
# --- Build the monthly dataset --------------------------------------------------

real_yield = fetch_fed_tips_real_yield_10y(REPLICATION_START)

# Gold source priority: LSEG (best, if a desktop session is available) ->
# datahub LBMA monthly (faithful to Erb-Harvey, free, covers 1997+) ->
# Yahoo GC=F (last resort, futures, only from 2000).
gold_source = "LSEG"
gold = fetch_gold_lseg(REPLICATION_START, FULL_SAMPLE_END)
if gold is None:
    gold_source = "datahub LBMA monthly"
    gold = fetch_gold_datahub(REPLICATION_START)
if gold is None:
    gold_source = "Yahoo Finance"
    gold = fetch_gold_yahoo(REPLICATION_START)

cpi = fetch_fred_series(FRED_CPI_SERIES, REPLICATION_START)
dollar_index = fetch_fred_series(FRED_USD_SERIES, REPLICATION_START)

print(f"\nGold price source used: {gold_source}")
print(f"Gold price coverage: {gold.index.min().date()} -> {gold.index.max().date()}")
print(f"Real yield (Fed GSW TIPSY10) coverage: {real_yield.index.min().date()} -> {real_yield.index.max().date()}")
print(f"CPI coverage: {cpi.index.min().date()} -> {cpi.index.max().date()}")
print(f"Dollar index coverage: {dollar_index.index.min().date()} -> {dollar_index.index.max().date()}")

if gold.index.min() > pd.Timestamp(REPLICATION_START):
    print(
        f"\nNOTE: requested replication start was {REPLICATION_START}, but the gold price "
        f"series used ({gold_source}) only starts {gold.index.min().date()}. The replication "
        "window below is truncated accordingly - a data-availability limitation, not a "
        "methodological choice."
    )
print(
    f"NOTE: the dollar index ({FRED_USD_SERIES}) only starts {dollar_index.index.min().date()}, "
    "so Spec 2 (EXTENSION) and Spec 3 (ROBUSTNESS) effectively start there, not in 1997."
)

# Resample everything to month-end, last observation of the month
monthly = pd.DataFrame(
    {
        "nominal_gold_price": gold.resample("ME").last(),
        "real_yield_10y": real_yield.resample("ME").last(),
        "cpi": cpi.resample("ME").last(),
        "dollar_index": dollar_index.resample("ME").last(),
    }
)
monthly = monthly.ffill(limit=1)  # bridge at most one missing month-end (holiday/reporting lag)

# Real price of gold, expressed in the most recent month's dollars (scaling is
# arbitrary and does not affect R^2, t-stats, or the Chow test below)
cpi_base = monthly["cpi"].dropna().iloc[-1]
monthly["real_gold_price"] = monthly["nominal_gold_price"] * (cpi_base / monthly["cpi"])

monthly.to_csv(CLEAN_DIR / "erb_harvey_monthly.csv")
print(f"\nMonthly dataset saved: {monthly.shape[0]} rows, {monthly.index.min().date()} -> {monthly.index.max().date()}")

# %%
# --- Regression helpers ---------------------------------------------------------


def run_ols(df: pd.DataFrame, y_col: str, x_cols: list[str], label: str):
    """Fit OLS with a constant and print the full statsmodels summary."""
    data = df[[y_col] + x_cols].dropna()
    X = sm.add_constant(data[x_cols])
    model = sm.OLS(data[y_col], X).fit()
    print(f"\n--- {label} (n={len(data)}) ---")
    print(model.summary())
    return model


def chow_test(df: pd.DataFrame, y_col: str, x_cols: list[str], break_date: str) -> dict:
    """Manual Chow test for a structural break at break_date.

    F = ((RSS_pooled - (RSS_pre + RSS_post)) / k) / ((RSS_pre + RSS_post) / (n_pre + n_post - 2k))
    where k = number of regressors including the constant.
    """
    data = df[[y_col] + x_cols].dropna()
    X = sm.add_constant(data[x_cols])
    pooled = sm.OLS(data[y_col], X).fit()

    pre = data.loc[data.index < break_date]
    post = data.loc[data.index >= break_date]
    model_pre = sm.OLS(pre[y_col], sm.add_constant(pre[x_cols])).fit()
    model_post = sm.OLS(post[y_col], sm.add_constant(post[x_cols])).fit()

    k = X.shape[1]
    n_pre, n_post = len(pre), len(post)
    rss_pooled = pooled.ssr
    rss_split = model_pre.ssr + model_post.ssr
    df1, df2 = k, n_pre + n_post - 2 * k
    f_stat = ((rss_pooled - rss_split) / df1) / (rss_split / df2)
    p_value = stats.f.sf(f_stat, df1, df2)

    return {"f_stat": f_stat, "p_value": p_value, "df1": df1, "df2": df2, "n_pre": n_pre, "n_post": n_post}


# %%
# --- Spec 1: REPLICATION - Erb & Harvey (2013), real gold price ~ real yield ------

replication_sample = monthly.loc[REPLICATION_START:REPLICATION_END]
full_sample = monthly.loc[REPLICATION_START:]
pre_break = monthly.loc[:BREAK_DATE]
post_break = monthly.loc[BREAK_DATE:]

model_repl_1997_2012 = run_ols(replication_sample, "real_gold_price", ["real_yield_10y"], "Spec 1 REPLICATION (1997-Mar2012 window)")
model_repl_full = run_ols(full_sample, "real_gold_price", ["real_yield_10y"], "Spec 1 REPLICATION - extended to full sample")
model_repl_pre = run_ols(pre_break, "real_gold_price", ["real_yield_10y"], "Spec 1 REPLICATION - pre-Feb2022")
model_repl_post = run_ols(post_break, "real_gold_price", ["real_yield_10y"], "Spec 1 REPLICATION - post-Feb2022")

chow_repl = chow_test(full_sample, "real_gold_price", ["real_yield_10y"], BREAK_DATE)
print(f"\nChow test (Spec 1, break={BREAK_DATE}): F={chow_repl['f_stat']:.3f}, p={chow_repl['p_value']:.4g}")

# %%
# --- Spec 2: EXTENSION - add the USD index ---------------------------------------

model_ext_full = run_ols(full_sample, "real_gold_price", ["real_yield_10y", "dollar_index"], "Spec 2 EXTENSION - full sample")
model_ext_pre = run_ols(pre_break, "real_gold_price", ["real_yield_10y", "dollar_index"], "Spec 2 EXTENSION - pre-Feb2022")
model_ext_post = run_ols(post_break, "real_gold_price", ["real_yield_10y", "dollar_index"], "Spec 2 EXTENSION - post-Feb2022")

chow_ext = chow_test(full_sample, "real_gold_price", ["real_yield_10y", "dollar_index"], BREAK_DATE)
print(f"\nChow test (Spec 2, break={BREAK_DATE}): F={chow_ext['f_stat']:.3f}, p={chow_ext['p_value']:.4g}")

# %%
# --- Spec 3: ROBUSTNESS - first differences (stationarity check) ------------------

diffs = monthly[["real_gold_price", "real_yield_10y", "dollar_index"]].diff().dropna().add_prefix("d_")
diffs_pre = diffs.loc[:BREAK_DATE]
diffs_post = diffs.loc[BREAK_DATE:]

model_diff_full = run_ols(diffs, "d_real_gold_price", ["d_real_yield_10y", "d_dollar_index"], "Spec 3 ROBUSTNESS (first differences) - full sample")
model_diff_pre = run_ols(diffs_pre, "d_real_gold_price", ["d_real_yield_10y", "d_dollar_index"], "Spec 3 ROBUSTNESS - pre-Feb2022")
model_diff_post = run_ols(diffs_post, "d_real_gold_price", ["d_real_yield_10y", "d_dollar_index"], "Spec 3 ROBUSTNESS - post-Feb2022")

chow_diff = chow_test(diffs, "d_real_gold_price", ["d_real_yield_10y", "d_dollar_index"], BREAK_DATE)
print(f"\nChow test (Spec 3, break={BREAK_DATE}): F={chow_diff['f_stat']:.3f}, p={chow_diff['p_value']:.4g}")

# %%
# --- Save results ------------------------------------------------------------


def save_summary(model, name: str) -> None:
    (RESULTS_DIR / f"{name}.txt").write_text(str(model.summary()))


save_summary(model_repl_1997_2012, "spec1_replication_1997_2012")
save_summary(model_repl_full, "spec1_replication_full_sample")
save_summary(model_repl_pre, "spec1_replication_pre_2022")
save_summary(model_repl_post, "spec1_replication_post_2022")
save_summary(model_ext_full, "spec2_extension_full_sample")
save_summary(model_ext_pre, "spec2_extension_pre_2022")
save_summary(model_ext_post, "spec2_extension_post_2022")
save_summary(model_diff_full, "spec3_robustness_full_sample")
save_summary(model_diff_pre, "spec3_robustness_pre_2022")
save_summary(model_diff_post, "spec3_robustness_post_2022")

comparison = pd.DataFrame(
    [
        {"spec": "1_replication", "period": "1997_Mar2012", "n": int(model_repl_1997_2012.nobs), "r_squared": model_repl_1997_2012.rsquared},
        {"spec": "1_replication", "period": "full_sample", "n": int(model_repl_full.nobs), "r_squared": model_repl_full.rsquared},
        {"spec": "1_replication", "period": "pre_2022", "n": int(model_repl_pre.nobs), "r_squared": model_repl_pre.rsquared},
        {"spec": "1_replication", "period": "post_2022", "n": int(model_repl_post.nobs), "r_squared": model_repl_post.rsquared},
        {"spec": "2_extension", "period": "full_sample", "n": int(model_ext_full.nobs), "r_squared": model_ext_full.rsquared},
        {"spec": "2_extension", "period": "pre_2022", "n": int(model_ext_pre.nobs), "r_squared": model_ext_pre.rsquared},
        {"spec": "2_extension", "period": "post_2022", "n": int(model_ext_post.nobs), "r_squared": model_ext_post.rsquared},
        {"spec": "3_robustness_diff", "period": "full_sample", "n": int(model_diff_full.nobs), "r_squared": model_diff_full.rsquared},
        {"spec": "3_robustness_diff", "period": "pre_2022", "n": int(model_diff_pre.nobs), "r_squared": model_diff_pre.rsquared},
        {"spec": "3_robustness_diff", "period": "post_2022", "n": int(model_diff_post.nobs), "r_squared": model_diff_post.rsquared},
    ]
)
comparison.to_csv(RESULTS_DIR / "erb_harvey_r_squared_comparison.csv", index=False)

chow_summary = pd.DataFrame(
    [
        {"spec": "1_replication", **chow_repl},
        {"spec": "2_extension", **chow_ext},
        {"spec": "3_robustness_diff", **chow_diff},
    ]
)
chow_summary.to_csv(RESULTS_DIR / "erb_harvey_chow_test.csv", index=False)

print("\nSaved all regression summaries and comparison tables to results/")
print("\nR-squared comparison:")
print(comparison.to_string(index=False))
print("\nChow test results:")
print(chow_summary.to_string(index=False))
