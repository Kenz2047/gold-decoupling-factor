# %% [markdown]
# # 01 - Data Collection
#
# Downloads the baseline macro series (FRED) and the XAU/USD price series
# (Yahoo Finance) used as the starting point for the Gold Decoupling Factor
# (GDF) project. Produces `data/clean/baseline_data.csv` and a sanity-check
# plot of XAU/USD vs. the 10Y real yield around the Feb-2022 structural break.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import yfinance as yf

# %%
# --- Configuration ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2000-01-01"
END_DATE = pd.Timestamp.today().strftime("%Y-%m-%d")
BREAK_DATE = "2022-02-24"  # Russia's invasion of Ukraine, commonly used as the regime-break date

# FRED series used as baseline macro drivers (public fredgraph.csv endpoint, no API key required)
FRED_SERIES = {
    "DFII10": "real_yield_10y",     # 10Y TIPS real yield
    "DGS10": "nominal_yield_10y",   # 10Y nominal Treasury yield
    "DTWEXBGS": "dollar_index",     # Broad trade-weighted USD index
    "DSWP10": "swap_rate_10y",      # 10Y USD swap rate - see discontinuation note below
}

GOLD_TICKER = "GC=F"  # COMEX gold continuous futures

# NOTE on DSWP10: FRED stopped publishing this series on 2016-10-28. This is
# NOT related to the 2023 LIBOR cessation (a common assumption) - the feed was
# discontinued years earlier for reasons unrelated to LIBOR. Forward-filling
# past 2016 would hold the swap rate artificially flat, so DSWP10 cannot serve
# as a live fiscal-stress / swap-spread proxy beyond 2016 and needs replacing
# with an alternative source (e.g. ICE swap rates, a TED-spread proxy, or a
# Bloomberg feed) for the actual GDF fiscal-stress signal.

# %%
# --- FRED data ---------------------------------------------------------------


def fetch_fred_series(series_ids: list[str], start_date: str) -> pd.DataFrame:
    """Fetch one or more FRED series via the public fredgraph.csv endpoint (no API key needed)."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    params = {"id": ",".join(series_ids), "cosd": start_date}
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    from io import StringIO

    df = pd.read_csv(StringIO(response.text))
    df = df.rename(columns={"observation_date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    for col in series_ids:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.set_index("date")


fred_raw = fetch_fred_series(list(FRED_SERIES.keys()), START_DATE)
fred_raw.to_csv(RAW_DIR / "fred_raw.csv")

print("FRED series coverage:")
for series_id in FRED_SERIES:
    first_valid = fred_raw[series_id].first_valid_index()
    last_valid = fred_raw[series_id].last_valid_index()
    print(f"  {series_id}: {first_valid.date()} -> {last_valid.date()}")

# %%
# --- LSEG (preferred where available) with FRED/Yahoo fallback ----------------
#
# LSEG generally carries far deeper history than the free public feeds, with no
# futures-roll artifacts for gold and (potentially) live replacements for the
# two FRED series that stopped updating (DSWP10) or start too late (DTWEXBGS,
# 2006). It requires LSEG Workspace (or Eikon) running locally and a valid App
# Key pasted into lseg-data.config.json (see chat for the exact setup steps).
#
# RIC confidence levels (unverified until tested against a live session):
#   - XAU=      : LBMA spot gold fixing - high confidence, standard RIC.
#   - .DXY      : ICE US Dollar Index - moderate confidence. NOTE this is a
#                 DIFFERENT index definition (6-currency ICE basket) than
#                 FRED's DTWEXBGS (broad trade-weighted basket), so it is kept
#                 as a separate column rather than silently spliced in.
#   - USDSB10Y= : USD 10Y IRS fixed rate - PLACEHOLDER, unverified. Confirm the
#                 correct RIC via Workspace's own code search ("USD 10 year
#                 swap rate") and edit LSEG_RICS below before relying on it.

LSEG_DESKTOP_PORTS = (9000, 9060)  # default LSEG Workspace/Eikon API proxy ports
LSEG_CHUNK_DAYS = 3650  # ~10 years per request, to stay under the API's per-request row cap

LSEG_RICS = {
    "gold": "XAU=",
    "dollar_index_dxy": ".DXY",
    "swap_rate_10y": "USDSB10Y=",  # UNVERIFIED - confirm in Workspace before trusting this series
}


def _lseg_desktop_reachable(timeout: float = 1.0) -> bool:
    """Quick probe for a running LSEG Workspace/Eikon desktop proxy.

    ld.open_session() retries internally for a long time before giving up when
    no desktop app is running, which stalls the whole script. Checking the
    proxy port first lets everything fall back to FRED/Yahoo immediately instead.
    """
    for port in LSEG_DESKTOP_PORTS:
        try:
            requests.get(f"http://localhost:{port}/api/status", timeout=timeout)
            return True
        except requests.exceptions.RequestException:
            continue
    return False


def open_lseg_session():
    """Open one shared LSEG session for all RIC pulls below. Returns the lseg.data module, or None."""
    if not _lseg_desktop_reachable():
        print("LSEG Workspace/Eikon desktop app not detected on localhost; skipping LSEG entirely.")
        return None

    import lseg.data as ld

    try:
        ld.open_session()
        print("Connection to LSEG: True")
        return ld
    except Exception as exc:
        print(f"LSEG session failed: {exc}")
        print("Connection to LSEG: False")
        return None


def fetch_lseg_history(ld, ric: str, start_date: str, end_date: str) -> pd.Series | None:
    """Pull one RIC's TR.PriceClose history in date chunks using an already-open LSEG session."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + pd.Timedelta(days=LSEG_CHUNK_DAYS - 1), end)
        try:
            hist = ld.get_history(universe=ric, fields=["TR.PriceClose"], start=cur, end=chunk_end, interval="daily")
            if hist is not None and not hist.empty:
                chunks.append(hist)
                print(f"  LSEG batch fetched {ric}: {cur.date()} -> {chunk_end.date()} ({len(hist)} rows)")
        except Exception as exc:
            print(f"  LSEG batch failed for {ric} ({cur.date()} -> {chunk_end.date()}): {exc}")
        cur = chunk_end + pd.Timedelta(days=1)

    if not chunks:
        print(f"  LSEG returned no usable data for {ric}")
        return None

    history = pd.concat(chunks).sort_index()
    history = history[~history.index.duplicated(keep="first")]
    close_col = next((c for c in history.columns if "close" in c.lower()), history.columns[0])
    series = history[close_col].rename(ric)
    series.index.name = "date"
    return series


def fetch_gold_yahoo(start_date: str, ticker: str = GOLD_TICKER) -> pd.Series:
    """Fetch daily gold futures history from Yahoo Finance (fallback)."""
    data = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)
    # yfinance returns a MultiIndex (Price, Ticker) for a single-ticker download; flatten it.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    series = data["Close"].rename("xau_usd")
    series.index.name = "date"
    return series


lseg = open_lseg_session()

gold_source = "LSEG"
gold_series = fetch_lseg_history(lseg, LSEG_RICS["gold"], START_DATE, END_DATE) if lseg else None
if gold_series is None:
    gold_source = "Yahoo Finance"
    gold_series = fetch_gold_yahoo(START_DATE)
gold_series = gold_series.rename("xau_usd")
gold_series.to_csv(RAW_DIR / "gold_raw.csv")
print(f"\nGold price source used: {gold_source}")
print(f"Gold price coverage: {gold_series.index.min().date()} -> {gold_series.index.max().date()}")

dollar_dxy = fetch_lseg_history(lseg, LSEG_RICS["dollar_index_dxy"], START_DATE, END_DATE) if lseg else None
if dollar_dxy is not None:
    dollar_dxy = dollar_dxy.rename("dollar_index_dxy_lseg")
    print(f"LSEG ICE DXY coverage: {dollar_dxy.index.min().date()} -> {dollar_dxy.index.max().date()} "
          "(different basket than FRED's DTWEXBGS - kept as a separate column, not spliced in)")

swap_lseg = fetch_lseg_history(lseg, LSEG_RICS["swap_rate_10y"], START_DATE, END_DATE) if lseg else None
if swap_lseg is not None:
    swap_lseg = swap_lseg.rename("swap_rate_10y_lseg")
    print(f"LSEG swap rate coverage: {swap_lseg.index.min().date()} -> {swap_lseg.index.max().date()} "
          "(RIC unverified - sanity-check the values before using this to extend DSWP10)")

if lseg:
    lseg.close_session()

# %%
# --- Merge and clean -----------------------------------------------------------

merged = fred_raw.rename(columns=FRED_SERIES).join(gold_series, how="outer")
for extra_series in (dollar_dxy, swap_lseg):
    if extra_series is not None:
        merged = merged.join(extra_series, how="outer")

merged = merged.sort_index()

# Forward-fill within each series' own observed span only. This bridges
# holidays and short reporting lags, but must NOT fabricate data for a
# discontinued series: DSWP10 (swap_rate_10y) really ends 2016-10-28, so a
# plain ffill would hold it flat for ~10 years of fake data. Instead, anything
# past a column's last real observation is left NaN.
last_valid = {col: merged[col].last_valid_index() for col in merged.columns}
merged = merged.ffill()
for col, last_date in last_valid.items():
    if last_date is not None:
        merged.loc[merged.index > last_date, col] = pd.NA

merged = merged.dropna(subset=["xau_usd"])  # keep only rows where gold price is available

merged.to_csv(CLEAN_DIR / "baseline_data.csv")
print(f"\nSaved merged baseline dataset: {merged.shape[0]} rows x {merged.shape[1]} columns")
print(f"Date range: {merged.index.min().date()} -> {merged.index.max().date()}")
print(f"Columns: {list(merged.columns)}")

# %%
# --- Sanity check plot: XAU/USD vs 10Y real yield, with Feb-2022 break line ----

fig, ax1 = plt.subplots(figsize=(12, 6))

ax1.plot(merged.index, merged["xau_usd"], color="darkgoldenrod", label=f"XAU/USD ({gold_source})")
ax1.set_xlabel("Date")
ax1.set_ylabel("XAU/USD", color="darkgoldenrod")
ax1.tick_params(axis="y", labelcolor="darkgoldenrod")

ax2 = ax1.twinx()
ax2.plot(merged.index, merged["real_yield_10y"], color="steelblue", label="10Y real yield (DFII10)")
ax2.set_ylabel("10Y real yield (%)", color="steelblue")
ax2.tick_params(axis="y", labelcolor="steelblue")

ax1.axvline(pd.Timestamp(BREAK_DATE), color="black", linestyle="--", linewidth=1, label="Feb-2022 regime break")

fig.suptitle("XAU/USD vs 10Y Real Yield - Pre/Post 2022 Regime Break")
fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.88))
fig.tight_layout()
fig.savefig(RESULTS_DIR / "sanity_check_xau_vs_real_yield.png", dpi=150)
plt.show()

print("\nSanity check plot saved to results/sanity_check_xau_vs_real_yield.png")
