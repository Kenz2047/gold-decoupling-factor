"""Shared, audited data fetchers.

Single source of truth for every price/macro series in the project, so all
scripts draw on the same audited inputs. See 02c_data_audit_and_rerun.py for the
provenance audit and cross-validation behind these choices.
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

LBMA_GOLD_PM_URL = "https://prices.lbma.org.uk/json/gold_pm.json"
FED_TIPS_CURVE_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

_UA = {"User-Agent": "Mozilla/5.0"}


def fetch_lbma_gold_pm() -> pd.Series:
    """Official LBMA Gold Price PM (USD/troy oz), daily, from 1968.

    The physical gold market's benchmark fixing - the same "London gold price"
    used by Erb & Harvey (2013) - published by LBMA and administered by ICE
    Benchmark Administration. Cross-validated against COMEX GC=F futures to
    within 0.48% on month-end values (return correlation 0.976).

    NOTE: LBMA states a licence from IBA is required for real-time or historical
    benchmark data used for pricing and valuation activities. Use here is
    academic; cite "LBMA / ICE Benchmark Administration".
    """
    resp = requests.get(LBMA_GOLD_PM_URL, headers=_UA, timeout=60)
    resp.raise_for_status()
    records = resp.json()
    series = pd.Series(
        {pd.Timestamp(r["d"]): r["v"][0] for r in records if r.get("v") and r["v"][0] is not None}
    ).sort_index()
    series.index.name = "date"
    return series.rename("gold_lbma_pm")


def fetch_fed_tips_real_yield_10y() -> pd.Series:
    """10Y zero-coupon TIPS real yield from the Federal Reserve Board's fitted
    Gurkaynak-Sack-Wright curve (series TIPSY10), daily from 1999.

    Preferred over FRED's DFII10 because it starts in 1999 rather than 2003.
    Validated against DFII10 over 5,892 overlapping days: correlation 0.9977,
    mean absolute difference 0.065pp.
    """
    resp = requests.get(FED_TIPS_CURVE_URL, headers=_UA, timeout=60)
    resp.raise_for_status()
    lines = resp.text.splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    df = pd.read_csv(StringIO("\n".join(lines[header_idx:])))
    df["Date"] = pd.to_datetime(df["Date"])
    series = pd.to_numeric(df.set_index("Date")["TIPSY10"], errors="coerce").dropna()
    series.index.name = "date"
    return series.rename("real_yield_10y")


def fetch_fred_series(series_id: str, start_date: str = "1990-01-01") -> pd.Series:
    """Fetch a FRED series via the public fredgraph.csv endpoint (no API key)."""
    resp = requests.get(FRED_CSV_URL, params={"id": series_id, "cosd": start_date}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text)).rename(columns={"observation_date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    series = pd.to_numeric(df.set_index("date")[series_id], errors="coerce").dropna()
    series.index.name = "date"
    return series.rename(series_id)


def weekly_gold_returns(freq: str = "W-FRI") -> pd.Series:
    """Weekly log returns of the LBMA gold benchmark, on a Friday-ending grid."""
    import numpy as np

    weekly_price = fetch_lbma_gold_pm().resample(freq).last().dropna()
    return np.log(weekly_price).diff().dropna().rename("gold_return")


GOLDHUB_DIR = Path(__file__).resolve().parent / "data" / "raw" / "goldhub"


SGE_BENCHMARK_START = "2016-04-19"   # Shanghai Gold Benchmark replaces Au9999


def fetch_local_gold_premium(market: str = "china",
                             consistent_construction: bool = True) -> pd.Series:
    """Local gold price premium/discount over the international price, US$/oz, daily.

    Source: World Gold Council Goldhub, `gold-premiums.xlsx`, downloaded manually
    (free account). China runs from 2003-04-25, India from 2012-01-24.

    Why this matters more than the other demand signals in this project: it is a
    PRICE, so it exists whether or not anyone chooses to report a quantity. Every
    other demand measure here depends on declaration - and the World Gold Council
    itself puts IMF-reported central-bank holdings at only 22-34% of its own
    estimate of official demand.

    Two limitations the WGC states and the report must repeat:

      * The series is a **5-day moving average**, so it is smoothed and lags.
      * The WGC calls it "a directional and indicative gauge of the market, not a
        trading metric".

    And one this project adds: the **Indian** series was retroactively restated in
    January 2025 under a revised methodology, so today's file is not what was
    observable in real time before then. Fine for contemporaneous attribution,
    look-ahead if used as a point-in-time predictor. The Chinese series carries no
    such note.

    `consistent_construction` (default True) trims the Chinese series to start on
    19 April 2016, when the Shanghai Gold Benchmark PM replaced the Au9999 spot
    contract in the formula. The change shifts the level significantly (+4.33 ->
    +8.02 US$/oz, HAC t = 2.90), so the two segments are not one series. The
    post-2022 result survives the restriction and in fact strengthens under it:
    +2.65 -> +15.11 US$/oz, t = 5.19, p < 0.0001 on 2,686 daily observations.

    The AM/PM asymmetry in the formula - Shanghai PM minus London AM - was checked
    and does not import intraday drift: the same-day gold return explains R-squared
    of 0.0005 to 0.0033 of the premium, with a negative sign, because Shanghai's
    afternoon fix precedes London's morning fix in clock time.
    """
    sheets = {"china": "Chinese premiums-discounts", "india": "Indian premiums-discounts"}
    if market not in sheets:
        raise ValueError(f"market must be one of {sorted(sheets)}, got {market!r}")

    path = GOLDHUB_DIR / "gold-premiums.xlsx"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download 'Local gold price premiums' from "
            "https://www.gold.org/goldhub/data/gold-premium (free Goldhub account) "
            "and save it there. See data/raw/goldhub/README.md.")

    # Rows 0-4 are title, methodology link, blank, series name and source.
    frame = pd.read_excel(path, sheet_name=sheets[market], header=None, skiprows=5,
                          usecols=[0, 1], names=["date", "premium"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    series = (frame.dropna(subset=["date", "premium"])
                   .set_index("date")["premium"].sort_index())
    series.index.name = "date"
    if market == "china" and consistent_construction:
        series = series.loc[SGE_BENCHMARK_START:]
    return series.rename(f"premium_{market}")


def fetch_above_ground_stock() -> pd.DataFrame:
    """Above-ground gold stock by holder, annual tonnes, 2010 onwards.

    Source: World Gold Council Goldhub, `above-ground-gold-stocks.xlsx`, compiled
    from Metals Focus and Refinitiv GFMS. Rows: Jewellery, Central banks, Private
    Investment (of which Bars & Coins and ETFs), Other, Total.

    This is the denominator the rest of the project lacked. Annual demand across
    every sector runs at roughly 2% of this stock, so quantity flows cannot move
    the price mechanically - the price is set by the reservation price of the
    holders of the other 98%. It is the reason flow-based signals fail here, and
    the reason that failure is a property of the data class rather than of the
    data quality.
    """
    path = GOLDHUB_DIR / "above-ground-gold-stocks.xlsx"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download 'Above-ground stock' from "
            "https://www.gold.org/goldhub/data/how-much-gold. See "
            "data/raw/goldhub/README.md.")

    raw = pd.read_excel(path, sheet_name="Above-ground stocks", header=None)
    years = pd.to_numeric(raw.iloc[2, 1:], errors="coerce")
    keep = years.notna()
    frame = {}
    for i in range(3, len(raw)):
        label = raw.iloc[i, 0]
        if not isinstance(label, str) or label.lower().startswith("source"):
            continue
        values = pd.to_numeric(raw.iloc[i, 1:][keep], errors="coerce")
        if values.notna().any():
            frame[label.strip()] = values.values
    out = pd.DataFrame(frame, index=pd.Index(years[keep].astype(int).values, name="year"))
    return out


def risk_free_rate(freq: str = "W-FRI", periods_per_year: float = 52.0) -> pd.Series:
    """3-month Treasury bill yield (DGS3MO), as a per-period rate on `freq`.

    Every strategy in this project is reported on EXCESS returns. A position of w
    in gold with the remainder in cash earns ``rf + w * (gold - rf)``, so applying
    the weight to ``gold - rf`` gives the strategy's excess return directly. That
    one step prices two things the raw-return convention gets wrong: idle cash
    earns the bill rate rather than zero, and leverage above 1x pays to finance
    itself. It matters here because DGS3MO averaged 4.2% after 2022 against 0.5%
    before, so the raw convention flatters the post-2022 period specifically.
    """
    annual = fetch_fred_series("DGS3MO", start_date="1990-01-01") / 100.0
    return (annual.resample(freq).last().ffill() / periods_per_year).rename("risk_free")
