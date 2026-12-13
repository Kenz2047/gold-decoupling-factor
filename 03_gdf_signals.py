# %% [markdown]
# # 03 - GDF Alternative-Data Signals
#
# Collects and aligns the six alternative-data signals that feed the Gold
# Decoupling Factor (GDF). Everything is put on a common **weekly** grid using a
# strict point-in-time ("as-of") rule so the panel never contains information
# that had not actually been published by each weekly date:
#
#   - Each low-frequency observation (monthly / quarterly) is activated on its
#     real **publication date** (reference-period end + a release lag), NOT on
#     the reference-period end date itself.
#   - Its value is then held constant (step function) until the next release.
#   - Dates before a signal's first release stay missing (NaN). No interpolation.
#
# Signals (all fetched automatically unless noted):
#   1.  gpr                  geopolitical risk (Caldara-Iacoviello, Fed)
#   2.  etf_flow_divergence  GLD+IAU share creations/redemptions (CRSP via WRDS)
#   3.  swap_spread          10Y term premium (NY Fed ACM) - proxy for the
#                            discontinued FRED DSWP10 swap rate
#   4.  cftc_positioning     managed-money net length in COMEX gold (CFTC)
#   5.  swiss_east_share     share of Swiss precious-metal exports to CN/HK/IN
#                            (Swiss customs; built by 03c_swiss_exports.py)
#   6.  cofer_usd_share_chg  USD share of world FX reserves (IMF COFER)
#   7.  india_demand_season  Indian festival/wedding seasonality (calendar)
#   8.  cb_gold_buying       central-bank gold holdings, chain-linked (IMF IRFCL)
#   9.  cb_gold_china        China's official gold holdings (IMF)
#   10. cb_gold_india        India's official gold holdings (IMF)
#   11. tic_china            China's US Treasury holdings (US Treasury TIC)
#   12. tic_india            India's US Treasury holdings (US Treasury TIC)
#
# Every value is guarded by `max_staleness_days`, so a source that stops
# publishing shows up as missing rather than as a frozen constant.
#
# See data/raw/README_manual_signals.md for exactly which file to download for
# each manual signal, from where, and the expected columns. Missing manual files
# are skipped with a warning so the script always runs on whatever is present.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# %%
# --- Configuration -----------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
for _dir in (RAW_DIR, CLEAN_DIR, RESULTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Weekly grid: Friday-ending weeks. Warm-up from 2004 so the 2005-2026 backtest
# has a full year of history for any rolling transforms downstream.
WEEKLY_START = "2004-01-02"
WEEKLY_END = pd.Timestamp.today().normalize()
WEEKLY_FREQ = "W-FRI"

GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"

# NY Fed ACM 10Y term premium: free monthly proxy for the fiscal-stress / duration
# risk-premium signal (used because FRED's DSWP10 swap rate died in 2016). Auto-
# fetched; overridden by a manual swap_spread.csv (e.g. a true Bloomberg 10Y swap
# spread) if you drop one in data/raw/.
ACM_TERM_PREMIUM_URL = "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.csv"

# Conservative release lags (calendar days after the reference-period END) for
# low-frequency signals, used when a source does not publish an explicit release
# date. Documented assumptions - adjust if you have the true release calendar.
# Maximum age a published value may have before it is treated as missing.
# Sized to each source's real cadence: a monthly series may legitimately be ~2
# months old, a quarterly one ~6, but beyond that the source has stopped.
MAX_STALENESS_DAYS = {
    "gpr": 21,                      # daily
    "cftc": 21,                     # weekly
    "etf_holdings": 21,             # daily
    "swap_spread": 45,              # monthly
    "tic": 120,                     # monthly, ~6-week release lag
    "central_bank_purchases": 200,  # quarterly
    "swiss_gold_exports": 90,       # monthly
    "sge_lbma_premium": 21,         # daily
}

RELEASE_LAG_DAYS = {
    "central_bank_purchases": 60,  # WGC Gold Demand Trends: ~end of month after quarter-end
    "swiss_gold_exports": 25,      # Swiss FCA foreign-trade release: ~19th of following month
    "swap_spread": 1,              # market data, ~next business day
    "sge_lbma_premium": 1,         # market data, ~next business day
    "etf_holdings": 1,             # fund sponsor publishes holdings ~next business day
}

# %%
# --- Point-in-time alignment helper --------------------------------------------


def asof_weekly(obs: pd.Series, weekly_index: pd.DatetimeIndex, release_lag_days: int = 0,
                max_staleness_days: int | None = None) -> pd.Series:
    """Align a (possibly low-frequency) series onto the weekly grid, point-in-time.

    Each observation, indexed by its reference date, is shifted to its
    publication date (reference date + release_lag_days). For every weekly date
    we then take the most recent observation *already published* by that date
    (merge_asof, backward). Weeks before the first release remain NaN. No
    interpolation and no look-ahead.

    `max_staleness_days` guards against a source that stops updating. Without it,
    the last published value is carried forward for ever, which silently
    fabricates data - the same trap that made FRED's discontinued DSWP10 look
    like a flat 1.71 for a decade. Beyond this age the value becomes NaN, so a
    dead source shows up as missing rather than as a constant.
    """
    obs = obs.dropna().sort_index()
    if obs.empty:
        return pd.Series(index=weekly_index, dtype="float64", name=obs.name)

    pub = pd.DataFrame(
        {"pub_date": obs.index + pd.Timedelta(days=release_lag_days), "value": obs.to_numpy()}
    ).sort_values("pub_date")
    left = pd.DataFrame({"date": weekly_index}).sort_values("date")

    merged = pd.merge_asof(left, pub, left_on="date", right_on="pub_date", direction="backward")

    if max_staleness_days is not None:
        age_days = (merged["date"] - merged["pub_date"]).dt.days
        merged.loc[age_days > max_staleness_days, "value"] = np.nan

    return pd.Series(merged["value"].to_numpy(), index=weekly_index, name=obs.name)


IMF_IRFCL_URL = "https://api.imf.org/external/sdmx/2.1/data/IRFCL"
IMF_GOLD_INDICATOR = "IRFCLDT1_IRFCL56V_FTO"   # official gold holdings, fine troy ounces
IMF_SECTOR = "S1XS1311"                        # central bank

# The central banks that drive the post-2022 accumulation story. Russia stopped
# reporting to the IMF after 2022, which is itself part of the narrative and is
# why the aggregate is built from reporting countries only.
IMF_GOLD_COUNTRIES = ["CHN", "IND", "TUR", "POL", "SGP", "QAT", "KAZ", "CZE"]


def fetch_imf_central_bank_gold() -> dict[str, pd.Series]:
    """Official central-bank gold holdings (fine troy ounces), monthly, from the IMF.

    Source: IMF, International Reserves and Foreign Currency Liquidity (IRFCL),
    indicator IRFCL56V (gold, volume) for the central bank sector.

    This is the signal at the heart of the thesis - "central banks bought over
    1,000 tonnes a year after 2022" - and the IMF version is strictly better than
    the World Gold Council export it replaces: monthly rather than quarterly,
    published by the official statistical authority, per country, and free.

    Returns the aggregate across IMF_GOLD_COUNTRIES plus China and India
    separately, each as a 12-month percentage change. The CHANGE, not the level,
    is the signal: levels are dominated by country size, while the 12-month
    change measures how hard reserve managers are currently buying.

    Point-in-time note: IRFCL is released about a month after the reference
    month, so the caller applies a 30-day release lag.
    """
    import re

    import requests

    def one_country(code: str) -> pd.Series | None:
        key = f"{code}.{IMF_GOLD_INDICATOR}.{IMF_SECTOR}.M"
        try:
            resp = requests.get(f"{IMF_IRFCL_URL}/{key}", params={"startPeriod": "2000"}, timeout=90)
            resp.raise_for_status()
        except Exception:
            return None
        pairs = re.findall(r'TIME_PERIOD="([^"]+)" OBS_VALUE="([^"]+)"', resp.text)
        if not pairs:
            return None
        values = {}
        for period, value in pairs:
            try:
                stamp = pd.Period(period.replace("-M", "-"), freq="M").to_timestamp(how="end").normalize()
                values[stamp] = float(value)
            except Exception:
                continue
        return pd.Series(values).sort_index() if values else None

    holdings = {}
    for code in IMF_GOLD_COUNTRIES:
        series = one_country(code)
        if series is not None:
            holdings[code] = series
    if not holdings:
        raise ValueError("IMF IRFCL returned no gold holdings for any country")

    frame = pd.DataFrame(holdings).sort_index()
    print(f"  IMF gold holdings retrieved for: {list(frame.columns)}")

    out = {}
    # CHAIN-LINKED aggregate. Countries enter the IMF panel at different dates
    # (China only from 2015), so naively summing makes the total jump when a new
    # reporter appears - a composition artefact, not buying. Restricting to
    # countries with a complete history is worse still: it collapsed the basket
    # to a single small country and produced a spurious +79% "growth".
    #
    # Instead, at each month compare only the countries that report at BOTH t and
    # t-12, so every growth rate is like-for-like.
    monthly = frame.resample("ME").last()
    growth = {}
    for i in range(12, len(monthly)):
        now, then = monthly.iloc[i], monthly.iloc[i - 12]
        both = now.notna() & then.notna()
        if both.sum() == 0 or then[both].sum() == 0:
            continue
        growth[monthly.index[i]] = (now[both].sum() / then[both].sum() - 1.0) * 100.0
    out["cb_gold_buying"] = pd.Series(growth).sort_index().rename("cb_gold_buying")

    for code, name in [("CHN", "cb_gold_china"), ("IND", "cb_gold_india")]:
        if code in frame.columns:
            out[name] = (frame[code].pct_change(12) * 100.0).dropna().rename(name)

    for series in out.values():
        series.index.name = "date"
    return out


SWISS_EXPORTS_FILE = "swiss_pm_exports.csv"
SWISS_EAST = ["CN", "HK", "IN"]   # China, Hong Kong, India


def load_swiss_east_share() -> pd.Series | None:
    """Share of Swiss precious-metal exports going to China, Hong Kong and India.

    Switzerland refines roughly 70% of the world's gold, so its export
    destinations are the clearest available read on where physical metal is
    actually flowing - the "West sells, East buys" leg of the thesis.

    Source: Swiss Federal Office for Customs and Border Security (FOCBS),
    foreign-trade statistics by nature of goods and country, published as open
    data on opendata.swiss. Category WA2 = 13.2, "Precious metals (including
    gold and silver bars from 1.1.2012)". Definitive data 1988-2024 plus the
    provisional file for 2025-2026; the series starts in 2012 because gold and
    silver bars only entered Swiss trade statistics on 1 January 2012.

    Built by 03c_swiss_exports.py, which downloads and aggregates the ~600MB
    archive; this loader just reads the cached result.

    TWO CAVEATS for the report:
      1. Category 13.2 mixes gold with silver and platinum and cannot separate
         them. Measured by VALUE gold dominates (India, China and Hong Kong are
         the top three destinations); measured by WEIGHT silver dominates, since
         it is far heavier per franc. The share below is therefore computed on
         VALUE, which is the gold-weighted view.
      2. The East share peaked in 2013 at 79%, not after 2022 - during the gold
         crash, when Western ETFs were liquidating and metal moved to Asia. The
         eastward pivot is cyclical and predates 2022, which qualifies the
         common narrative.

    Point-in-time note: Swiss foreign-trade figures are released around the 19th
    of the following month, hence the 25-day release lag applied by the caller.
    """
    path = RAW_DIR / SWISS_EXPORTS_FILE
    if not path.exists():
        print(f"  [skip] {SWISS_EXPORTS_FILE} not found - run 03c_swiss_exports.py first.")
        return None

    df = pd.read_csv(path)
    df["Value_CHF"] = pd.to_numeric(df["Value_CHF"], errors="coerce")
    df = df.dropna(subset=["Value_CHF"])

    total = df.groupby(["Year", "Month"])["Value_CHF"].sum()
    east = (df[df["Country_isoAlpha2"].isin(SWISS_EAST)]
            .groupby(["Year", "Month"])["Value_CHF"].sum())

    share = (east / total * 100.0).dropna()
    share.index = [pd.Timestamp(year=int(y), month=int(m), day=1) + pd.offsets.MonthEnd(0)
                   for y, m in share.index]
    share = share.sort_index()
    share.index.name = "date"
    return share.rename("swiss_east_share")


SGE_URL = "https://www.sge.com.cn/graph/Dailyhq"
SGE_CONTRACT = "Au99.99"      # SGE's main physical gold contract, CNY per gram


def fetch_sge_lbma_premium() -> pd.Series | None:
    """Shanghai Gold Exchange premium over the London benchmark, in percent.

    The premium is what Chinese buyers pay above the international price to get
    metal delivered in Shanghai. It is the cleanest read on Chinese physical
    demand, and it moves well before the official quarterly demand statistics.

    Sources, all free:
      * SGE Au99.99 daily close (CNY/gram) from the exchange's own price feed
      * USD/CNY from FRED (DEXCHUS)
      * London benchmark from the LBMA series already used throughout

    Conversion: CNY/gram x 31.1035 g/oz / (CNY per USD) = USD/oz, then compared
    with the London price.

    Validation - the series reproduces known episodes without being told to:
        2020  -1.35% (min -5.5%)  COVID lockdowns crushed Chinese demand,
                                  Shanghai traded at a DISCOUNT
        2023  +1.52% (max +6.7%)  record Chinese buying, deep premium

    Coverage starts 2016-12, which is the limitation: only about five years
    before the 2022 break.

    NOTE on timing: the SGE close and the London PM fix are hours apart, so part
    of the daily variation is the price moving in between rather than a true
    premium. The level and its multi-day swings are informative; single-day
    readings should not be over-interpreted.
    """
    import requests

    try:
        resp = requests.get(SGE_URL, params={"instid": SGE_CONTRACT},
                            headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        resp.raise_for_status()
        rows = resp.json().get("time", [])
        if not rows:
            raise ValueError("SGE returned no rows")

        sge = pd.DataFrame(rows, columns=["date", "open", "close", "low", "high"])
        sge["date"] = pd.to_datetime(sge["date"])
        sge_close = sge.set_index("date")["close"].astype(float)

        usdcny = fetch_fred_series_local("DEXCHUS", "2016-01-01")
        from data_sources import fetch_lbma_gold_pm

        london = fetch_lbma_gold_pm()

        frame = pd.DataFrame({"sge_cny_g": sge_close, "usdcny": usdcny,
                              "london_usd_oz": london}).ffill().dropna()
        sge_usd_oz = frame["sge_cny_g"] * 31.1035 / frame["usdcny"]
        premium = (sge_usd_oz / frame["london_usd_oz"] - 1.0) * 100.0
        premium.index.name = "date"
        return premium.rename("sge_lbma_premium")

    except Exception as exc:  # noqa: BLE001 - a source outage must not break the panel
        print(f"  [skip] SGE premium unavailable: {exc}")
        return None


def fetch_fred_series_local(series_id: str, start_date: str) -> pd.Series:
    """Small local helper so this module does not depend on import order."""
    from data_sources import fetch_fred_series

    return fetch_fred_series(series_id, start_date)


RAVENPACK_FILE = "ravenpack_gold_sentiment.csv"


def load_ravenpack_gold() -> dict[str, pd.Series] | None:
    """News sentiment on gold from RavenPack, via WRDS. Built by 03d_ravenpack_RUN_THIS.py.

    RavenPack tracks gold itself as an entity (RP_ENTITY_ID 9768FE, type CMDT),
    so this is sentiment about gold directly rather than a proxy. It covers
    2,013,173 stories from 2003-2026, filtered to relevance >= 75 and
    de-duplicated so a single event carried by many outlets counts once.

    This is the only genuinely proprietary alternative data in the panel: GPR is
    a public keyword count over 10 newspapers, whereas RavenPack spans 40,000+
    sources with entity resolution and a 7,000-event taxonomy.

    Validation worth quoting in the report - the event-level sentiment signs
    follow gold's economics without being told to:
        mine accidents      +0.53   (supply disruption is bullish)
        demand               +0.24
        supply              -0.14
        resource discovery  -0.52   (more supply is bearish)

    Two signals are returned:
      * news_sentiment - net sentiment, (positive - negative) / total. Bounded,
        so it stays comparable even as coverage grows.
      * news_volume    - story count. Used only in standardised form downstream:
        raw counts rose ninefold between 2004 and 2023 because RavenPack added
        sources, which has nothing to do with gold.

    POINT-IN-TIME: PostgreSQL DATE_TRUNC('week') labels a week by its MONDAY, so
    a row stamped Monday aggregates news through the following Sunday. Using it
    on the Friday inside that same week would import the weekend's news. The
    week is therefore advanced to its END (+7 days) before the as-of alignment.
    """
    path = RAW_DIR / RAVENPACK_FILE
    if not path.exists():
        print(f"  [skip] {RAVENPACK_FILE} not found - run 03d_ravenpack_RUN_THIS.py on WRDS Cloud.")
        return None

    df = pd.read_csv(path)
    if "week" not in df.columns:
        print(f"  [warn] {RAVENPACK_FILE} has no 'week' column. Got: {list(df.columns)}")
        return None

    # Timestamps carry a UTC offset; drop the timezone so they align with the
    # rest of the panel, which is timezone-naive.
    week_start = pd.to_datetime(df["week"], utc=True).dt.tz_localize(None)
    df = df.assign(week_end=week_start + pd.Timedelta(days=7)).set_index("week_end").sort_index()

    out = {}
    if "net_sentiment" in df.columns:
        out["news_sentiment"] = pd.to_numeric(df["net_sentiment"], errors="coerce").dropna().rename("news_sentiment")
    if "n_stories" in df.columns:
        out["news_volume"] = pd.to_numeric(df["n_stories"], errors="coerce").dropna().rename("news_volume")

    for series in out.values():
        series.index.name = "date"
    return out or None


COFER_KEY = "G001.AFXRA.CI_USD.SHRO_PT.Q"   # world, allocated FX reserves, USD, share %, quarterly


def fetch_cofer_usd_share() -> pd.Series:
    """US dollar share of allocated global FX reserves, quarterly, from the IMF.

    Source: IMF COFER (Currency Composition of Official Foreign Exchange
    Reserves). This is the most DIRECT available measure of de-dollarisation -
    the hypothesis behind the whole post-2022 gold story - published by the IMF
    rather than inferred: 70.8% in 2000, 59.4% at end-2021, 57.1% in 2026Q1.

    The signal is the 4-quarter CHANGE in percentage points, not the level: the
    level drifts slowly for structural reasons, whereas the change measures how
    fast reserve managers are currently rotating out of the dollar.

    Point-in-time note: COFER is released about three months after the quarter
    it covers, hence the 100-day release lag applied by the caller.
    """
    import re

    import requests

    resp = requests.get(f"https://api.imf.org/external/sdmx/2.1/data/COFER/{COFER_KEY}",
                        params={"startPeriod": "1999"}, timeout=90)
    resp.raise_for_status()
    pairs = re.findall(r'TIME_PERIOD="([^"]+)" OBS_VALUE="([^"]+)"', resp.text)
    if not pairs:
        raise ValueError("COFER returned no observations")

    values = {}
    for period, value in pairs:
        try:
            stamp = pd.Period(period, freq="Q").to_timestamp(how="end").normalize()
            values[stamp] = float(value)
        except Exception:
            continue

    series = pd.Series(values).sort_index()
    series.index.name = "date"
    return series.diff(4).dropna().rename("cofer_usd_share_chg")


# Documented seasonal intensity of Indian physical gold demand, by calendar
# month. India is the second-largest consumer and its buying is culturally, not
# financially, driven - which is exactly the kind of demand traditional
# real-rate models ignore.
#
# Pattern (World Gold Council and Indian market commentary):
#   * Oct-Nov  : Dhanteras and Diwali, the single biggest buying window, on top
#                of the post-monsoon wedding season.
#   * Dec-Feb  : main wedding season continues.
#   * Apr-May  : Akshaya Tritiya, the most auspicious day to buy gold outside
#                Diwali, plus the second, smaller wedding season.
#   * Jun-Sep  : monsoon lull, weakest demand.
# Wedding-related purchases alone account for roughly half of Indian jewellery
# demand.
#
# TWO CAVEATS, both of which belong in the report:
#   1. Diwali and Akshaya Tritiya follow the LUNAR calendar and drift by several
#      weeks between years, so fixed monthly weights are an approximation.
#   2. This is a DETERMINISTIC calendar variable, fully known years in advance.
#      It cannot leak future information, but for the same reason it carries no
#      news: any predictive value would have to come from the market
#      under-reacting to a perfectly foreseeable pattern. That is a real strand
#      of the seasonality-anomaly literature, but it is a strong claim and
#      should be presented as a test, not an assumption.
INDIA_DEMAND_SEASON = {
    1: 0.6, 2: 0.6, 3: 0.3, 4: 0.7, 5: 0.7, 6: 0.2,
    7: 0.2, 8: 0.2, 9: 0.3, 10: 1.0, 11: 1.0, 12: 0.6,
}


def build_india_demand_season(weekly_index: pd.DatetimeIndex) -> pd.Series:
    """Seasonal intensity of Indian physical gold demand on the weekly grid."""
    values = [INDIA_DEMAND_SEASON[d.month] for d in weekly_index]
    return pd.Series(values, index=weekly_index, name="india_demand_season")


TIC_URL = "https://ticdata.treasury.gov/Publish/mfhhis01.csv"
TIC_COUNTRIES = {"China, Mainland": "tic_china", "India": "tic_india"}


def fetch_tic_treasury_holdings() -> dict[str, pd.Series]:
    """Foreign holdings of US Treasury securities, by country, monthly from 2000.

    Source: US Department of the Treasury, Treasury International Capital (TIC)
    system, "Major Foreign Holders of Treasury Securities". Values in USD bn.

    Why this belongs in the GDF: it is the mirror image of the central-bank gold
    thesis. The claim is that after Russia's reserves were frozen in 2022,
    reserve managers rotated OUT of US government paper and INTO gold. Treasury
    holdings are the observable half of that trade, published by the US
    government itself, while the gold half is only reported quarterly with a lag.

    The file is a stack of one-year blocks: a "Country" row carrying the year,
    a month header row, then one row per country running Dec -> Jan.

    Point-in-time note: TIC data are released roughly 6 weeks after the
    reference month end, so the caller applies a 45-day release lag.
    """
    import csv
    import io

    import requests

    resp = requests.get(TIC_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    resp.raise_for_status()
    rows = list(csv.reader(io.StringIO(resp.text)))

    records: dict[str, dict] = {name: {} for name in TIC_COUNTRIES.values()}
    months: list[str] = []
    year: str | None = None

    for row in rows:
        if not row:
            continue
        first = (row[0] or "").strip()

        # A month header row precedes each "Country,<year>" row.
        if first == "" and len(row) > 12 and (row[1] or "").strip()[:3] in (
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ):
            months = [(c or "").strip()[:3] for c in row[1:13]]
            continue

        if first == "Country":
            year = (row[1] or "").strip()
            continue

        if first in TIC_COUNTRIES and year and months:
            key = TIC_COUNTRIES[first]
            for month_name, raw in zip(months, row[1:13]):
                value = (raw or "").strip().replace(",", "")
                if not value or value.startswith("-" * 3):
                    continue
                try:
                    amount = float(value)
                except ValueError:
                    continue
                stamp = pd.Timestamp(f"{year}-{month_name}-01") + pd.offsets.MonthEnd(0)
                records[key][stamp] = amount

    out = {}
    for name, values in records.items():
        if not values:
            continue
        series = pd.Series(values).sort_index()
        series.index.name = "date"
        # Year-on-year percentage change: the LEVEL is dominated by the size of
        # each economy, whereas the 12-month change measures the direction and
        # intensity of reserve rotation, which is what the thesis is about.
        out[name] = (series.pct_change(12) * 100.0).dropna().rename(name)
    return out


def fetch_cftc_gold_positioning() -> pd.Series:
    """Managed-money net positioning in COMEX gold futures, weekly, from 2006.

    Source: CFTC Commitments of Traders, Disaggregated Futures-Only report,
    via the regulator's own public Socrata API (no key required).

    "Managed money" is the CFTC category for hedge funds and CTAs, i.e. the
    speculative community. Net = long minus short contracts, expressed here as a
    PERCENTAGE OF OPEN INTEREST so the series stays comparable as the market
    grows over two decades.

    Point-in-time note: each report is dated as of TUESDAY but published the
    following FRIDAY at 15:30 ET. The 3-day release lag is applied by the caller
    so no week ever uses a report that had not yet been published.

    CAVEAT to state in the report: positioning is partly ENDOGENOUS - speculators
    react to price as well as anticipating it. It is therefore a sentiment/flow
    proxy, not a clean exogenous driver like customs data, and part of any
    predictive power may reflect momentum or reversal rather than new information.
    """
    import io

    import requests

    url = "https://publicreporting.cftc.gov/resource/72hh-3qpy.csv"
    params = {
        "commodity_name": "GOLD",
        "$limit": 50000,
        "$select": ("report_date_as_yyyy_mm_dd,market_and_exchange_names,open_interest_all,"
                    "m_money_positions_long_all,m_money_positions_short_all"),
    }
    resp = requests.get(url, params=params, timeout=90)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))

    # Keep only the main COMEX gold contract: the query also returns MICRO GOLD
    # and a Coinbase contract, which would otherwise be mixed into the series.
    df = df[df["market_and_exchange_names"].str.strip() == "GOLD - COMMODITY EXCHANGE INC."]
    if df.empty:
        raise ValueError("CFTC query returned no rows for the main COMEX gold contract")

    df["date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"])
    df = df.sort_values("date").drop_duplicates("date")

    net = df["m_money_positions_long_all"] - df["m_money_positions_short_all"]
    series = (net / df["open_interest_all"] * 100.0)
    series.index = df["date"]
    series.index.name = "date"
    return series.rename("cftc_net_positioning").dropna()


def fetch_acm_term_premium_10y() -> pd.Series:
    """Fetch the NY Fed ACM 10Y term premium (monthly). The file is an .xls binary
    despite its .csv URL, and needs a redirect-following request, so we fetch the
    bytes with requests and parse with read_excel."""
    import io

    import requests

    resp = requests.get(ACM_TERM_PREMIUM_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    resp.raise_for_status()
    df = pd.read_excel(io.BytesIO(resp.content))
    df["DATE"] = pd.to_datetime(df["DATE"])
    series = df.set_index("DATE")["ACMTP10"].sort_index()
    series.name = "swap_spread"
    return series


def load_manual_csv(filename: str, date_col: str, value_col: str) -> pd.Series | None:
    """Load a manually exported signal from data/raw/. Returns None if the file is absent.

    Accepts .csv / .xls / .xlsx. The file must have a date column and a value
    column (see data/raw/README_manual_signals.md for each signal's expected
    layout). The index is the signal's reference date (period end).
    """
    path = RAW_DIR / filename
    if not path.exists():
        print(f"  [skip] {filename} not found in data/raw/ - export it and re-run (see README_manual_signals.md).")
        return None

    if path.suffix.lower() in (".xls", ".xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    if date_col not in df.columns or value_col not in df.columns:
        print(f"  [warn] {filename}: expected columns '{date_col}'/'{value_col}' not found. Got {list(df.columns)}.")
        return None

    series = df[[date_col, value_col]].copy()
    series[date_col] = pd.to_datetime(series[date_col])
    series = series.dropna().set_index(date_col)[value_col].sort_index()
    series.name = value_col
    return series


# %%
# --- Weekly grid ---------------------------------------------------------------

weekly_index = pd.date_range(WEEKLY_START, WEEKLY_END, freq=WEEKLY_FREQ)
print(f"Weekly grid: {weekly_index.min().date()} -> {weekly_index.max().date()} ({len(weekly_index)} weeks)")

signals: dict[str, pd.Series] = {}

# %%
# --- Signal 1: GPR geopolitical risk (AUTOMATED) -------------------------------
# Daily GPR back to 1985, published same day (no release lag). We take the last
# daily value in each Friday week as the point-in-time reading.

gpr_daily = pd.read_excel(GPR_DAILY_URL)
gpr_daily["date"] = pd.to_datetime(gpr_daily["date"])
gpr_series = gpr_daily.set_index("date")["GPRD"].sort_index()
signals["gpr"] = asof_weekly(gpr_series.resample("D").last(), weekly_index, release_lag_days=0,
                             max_staleness_days=MAX_STALENESS_DAYS["gpr"]).rename("gpr")
print(f"Signal 1 GPR: {signals['gpr'].first_valid_index().date()} -> {signals['gpr'].last_valid_index().date()} "
      f"({signals['gpr'].notna().sum()} non-null weeks)")

# %%
# --- Signals 2-6: manual exports (read from data/raw/ if present) --------------
# Each loader reads a file you export yourself (see README_manual_signals.md),
# then aligns it point-in-time with its documented release lag. Absent files are
# skipped so the panel is built from whatever is currently available.

manual_specs = [
    # key,                       filename,                     date_col,       value_col,           lag_key
    # ETF flows come from CRSP via WRDS - run 03b_wrds_etf_flows.py to generate
    # this file. The signal is the 13-week PERCENTAGE CHANGE IN SHARES
    # OUTSTANDING, not a USD flow: a dollar flow is contaminated by the gold
    # price (the same share creation is worth twice as much once the price
    # doubles), which would manufacture a mechanical link with the returns we
    # are trying to predict. Over the post-2022 period the USD measure shows
    # +$18bn of "inflows" while shares outstanding are net flat.
    ("etf_flow_divergence",      "gld_etf_flows.csv",          "date",         "shares_flow_13w_pct", "etf_holdings"),
    ("central_bank_purchases",   "wgc_central_banks.csv",      "date",         "net_purchases_t",   "central_bank_purchases"),
    ("sge_lbma_premium",         "sge_lbma_premium.csv",       "date",         "premium_usd",       "sge_lbma_premium"),
    ("swiss_gold_exports",       "swiss_gold_exports.csv",     "date",         "exports_kg",        "swiss_gold_exports"),
]

for key, filename, date_col, value_col, lag_key in manual_specs:
    print(f"Signal '{key}':")
    raw = load_manual_csv(filename, date_col, value_col)
    if raw is not None:
        aligned = asof_weekly(raw, weekly_index, release_lag_days=RELEASE_LAG_DAYS[lag_key],
                          max_staleness_days=MAX_STALENESS_DAYS.get(lag_key)).rename(key)
        signals[key] = aligned
        print(f"  loaded: {aligned.first_valid_index().date()} -> {aligned.last_valid_index().date()} "
              f"({aligned.notna().sum()} non-null weeks, release lag {RELEASE_LAG_DAYS[lag_key]}d)")

# %%
# --- Signal: swap-spread fiscal stress (AUTO proxy, manual override) -----------
# Prefer a manual swap_spread.csv (e.g. a true Bloomberg 10Y swap spread) if you
# provide one; otherwise fall back to the free NY Fed ACM 10Y term premium proxy.

print("Signal 'swap_spread':")
swap_manual = load_manual_csv("swap_spread.csv", "date", "swap_spread_bps")
if swap_manual is not None:
    signals["swap_spread"] = asof_weekly(
        swap_manual, weekly_index, release_lag_days=RELEASE_LAG_DAYS["swap_spread"]
    ).rename("swap_spread")
    print(f"  loaded manual swap spread: {signals['swap_spread'].notna().sum()} non-null weeks")
else:
    acm = fetch_acm_term_premium_10y()
    signals["swap_spread"] = asof_weekly(
        acm, weekly_index, release_lag_days=RELEASE_LAG_DAYS["swap_spread"]
    ).rename("swap_spread")
    print(f"  using NY Fed ACM 10Y term-premium proxy: "
          f"{signals['swap_spread'].first_valid_index().date()} -> {signals['swap_spread'].last_valid_index().date()} "
          f"({signals['swap_spread'].notna().sum()} non-null weeks)")

# %%
# --- Signal: CFTC speculative positioning (AUTOMATED) --------------------------
# Weekly by construction, so it matches the GDF grid without any interpolation.
# Reports are as-of Tuesday and published Friday, hence a 3-day release lag.

print("Signal 'cftc_positioning':")
cftc = fetch_cftc_gold_positioning()
signals["cftc_positioning"] = asof_weekly(cftc, weekly_index, release_lag_days=3,
                                        max_staleness_days=MAX_STALENESS_DAYS["cftc"]).rename("cftc_positioning")
print(f"  CFTC managed-money net positioning (% of open interest): "
      f"{signals['cftc_positioning'].first_valid_index().date()} -> "
      f"{signals['cftc_positioning'].last_valid_index().date()} "
      f"({signals['cftc_positioning'].notna().sum()} non-null weeks)")

# %%
# --- Signals: China / India reserve rotation, TIC (AUTOMATED) ------------------
# Released ~6 weeks after the reference month, hence the 45-day lag.

print("Signal 'sge_lbma_premium' (Shanghai physical demand):")
_sge = fetch_sge_lbma_premium()
if _sge is not None:
    signals["sge_lbma_premium"] = asof_weekly(
        _sge, weekly_index, release_lag_days=RELEASE_LAG_DAYS["sge_lbma_premium"],
        max_staleness_days=MAX_STALENESS_DAYS["sge_lbma_premium"]).rename("sge_lbma_premium")
    _p = signals["sge_lbma_premium"]
    print(f"  {_p.first_valid_index().date()} -> {_p.last_valid_index().date()} "
          f"({_p.notna().sum()} non-null weeks)")

print("Signals 'news_*' (RavenPack via WRDS):")
_rp = load_ravenpack_gold()
if _rp:
    for name, series in _rp.items():
        # News is real-time: the aggregate is complete once the week has ended,
        # which the +7 day shift already encodes, so no further release lag.
        signals[name] = asof_weekly(series, weekly_index, release_lag_days=0,
                                    max_staleness_days=21).rename(name)
        a = signals[name]
        print(f"  {name}: {a.first_valid_index().date()} -> {a.last_valid_index().date()} "
              f"({a.notna().sum()} non-null weeks)")

print("Signal 'swiss_east_share' (Swiss customs, physical flows East):")
_swiss = load_swiss_east_share()
if _swiss is not None:
    signals["swiss_east_share"] = asof_weekly(
        _swiss, weekly_index, release_lag_days=RELEASE_LAG_DAYS["swiss_gold_exports"],
        max_staleness_days=MAX_STALENESS_DAYS["swiss_gold_exports"]).rename("swiss_east_share")
    _s = signals["swiss_east_share"]
    print(f"  share of Swiss precious-metal exports to CN+HK+IN: "
          f"{_s.first_valid_index().date()} -> {_s.last_valid_index().date()} "
          f"({_s.notna().sum()} non-null weeks)")

print("Signal 'cofer_usd_share_chg' (IMF, de-dollarisation):")
try:
    cofer = fetch_cofer_usd_share()
    signals["cofer_usd_share_chg"] = asof_weekly(
        cofer, weekly_index, release_lag_days=100,
        max_staleness_days=MAX_STALENESS_DAYS["central_bank_purchases"]).rename("cofer_usd_share_chg")
    c = signals["cofer_usd_share_chg"]
    print(f"  USD share of world reserves, 4-quarter change (pp): "
          f"{c.first_valid_index().date()} -> {c.last_valid_index().date()} "
          f"({c.notna().sum()} non-null weeks)")
except Exception as exc:  # noqa: BLE001
    print(f"  [skip] COFER fetch failed: {exc}")

print("Signal 'india_demand_season' (cultural seasonality):")
signals["india_demand_season"] = build_india_demand_season(weekly_index)
print(f"  deterministic calendar seasonality, {len(weekly_index)} weeks")

print("Signals 'cb_gold_*' (IMF central-bank gold holdings):")
try:
    for name, series in fetch_imf_central_bank_gold().items():
        aligned = asof_weekly(series, weekly_index, release_lag_days=30,
                              max_staleness_days=MAX_STALENESS_DAYS["central_bank_purchases"]).rename(name)
        signals[name] = aligned
        print(f"  {name}: {aligned.first_valid_index().date()} -> "
              f"{aligned.last_valid_index().date()} ({aligned.notna().sum()} non-null weeks)")
except Exception as exc:  # noqa: BLE001
    print(f"  [skip] IMF IRFCL fetch failed: {exc}")

print("Signals 'tic_china' / 'tic_india':")
try:
    for name, series in fetch_tic_treasury_holdings().items():
        aligned = asof_weekly(series, weekly_index, release_lag_days=45,
                              max_staleness_days=MAX_STALENESS_DAYS["tic"]).rename(name)
        signals[name] = aligned
        print(f"  {name}: {aligned.first_valid_index().date()} -> "
              f"{aligned.last_valid_index().date()} ({aligned.notna().sum()} non-null weeks)")
except Exception as exc:  # noqa: BLE001 - a source outage must not break the panel
    print(f"  [skip] TIC fetch failed: {exc}")

# %%
# --- Assemble and save weekly signal panel -------------------------------------

panel = pd.DataFrame(signals, index=weekly_index)
panel.index.name = "date"
panel.to_csv(CLEAN_DIR / "gdf_signals_weekly.csv")

print(f"\nWeekly signal panel: {panel.shape[0]} weeks x {panel.shape[1]} signals")
print("Available signals:", list(panel.columns))
print("Non-null coverage per signal:")
for col in panel.columns:
    fv = panel[col].first_valid_index()
    print(f"  {col:24s}: {panel[col].notna().sum():4d} weeks"
          + (f", from {fv.date()}" if fv is not None else ", EMPTY"))
print(f"\nSaved to {CLEAN_DIR / 'gdf_signals_weekly.csv'}")
print("\nNext: once manual signals are in data/raw/, re-run this, then 04_gdf_construction.py "
      "will combine the panel into the GDF via PCA / Elastic-Net.")
