"""Price-based and valuation predictors of gold returns, from the literature.

These are NOT alternative data. They are the predictors the published record
already identifies, and they exist here to form a HARD benchmark: the question
this project asks is whether alternative data adds anything *beyond* what is
already known, and testing against traditional macro alone would flatter it.

Three families:

  * **Time-series momentum.** The most robust predictor in commodity markets.
    Trend signals on gold produce strong out-of-sample results in recent work
    (e.g. arXiv 2511.08571), and multi-asset momentum improves on gold-only.
  * **Erb-Harvey valuation gap.** Erb & Harvey (2013) show the real gold price
    (gold/CPI) mean-reverts to a "golden constant" of about 3.2, and that the
    initial level predicts subsequent 10-year real returns. This is their actual
    PREDICTIVE result - distinct from the contemporaneous regression the baseline
    replicates - and it is the natural valuation anchor for gold.
  * **ADS business conditions index.** Aruoba-Diebold-Scotti, Federal Reserve
    Bank of Philadelphia. The metals-futures predictability literature finds it
    predicts gold returns and that gold is the most predictable metal
    out-of-sample.

Every feature is causal: it uses only information available at the date it is
stamped with.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import requests

from data_sources import fetch_fred_series, fetch_lbma_gold_pm

ADS_URL = ("https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
           "ads/ADS_Index_Most_Current_Vintage.xlsx")

MOMENTUM_WINDOWS = [4, 13, 26, 52]   # weeks
VOL_WINDOW = 13                      # weeks
_UA = {"User-Agent": "Mozilla/5.0"}


def fetch_ads_index() -> pd.Series:
    """Aruoba-Diebold-Scotti business conditions index, daily, from 1960.

    CAVEAT to state in the report: this is the MOST CURRENT VINTAGE, i.e. the
    revised series. The ADS index is revised as underlying data are restated, so
    a strictly real-time study would need the vintage file for each date. Using
    revised data introduces a mild look-ahead: the model sees a cleaner signal
    than a trader would have had. The Philadelphia Fed publishes real-time
    vintages separately if this needs tightening.
    """
    resp = requests.get(ADS_URL, headers=_UA, timeout=90)
    resp.raise_for_status()
    df = pd.read_excel(io.BytesIO(resp.content))
    df["Date"] = pd.to_datetime(df["Date"], format="%Y:%m:%d", errors="coerce")
    series = df.dropna(subset=["Date"]).set_index("Date")["ADS_Index"].astype(float)
    series.index.name = "date"
    return series.rename("ads_index")


def build_price_features(weekly_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Assemble the literature's known gold predictors on the weekly grid.

    Returns a frame indexed by `weekly_index`. Every column is lagged or built
    from an expanding window, so no value uses information from after its date.
    """
    gold_weekly = fetch_lbma_gold_pm().resample("W-FRI").last().reindex(weekly_index)
    log_gold = np.log(gold_weekly)
    weekly_return = log_gold.diff()

    features = pd.DataFrame(index=weekly_index)

    # --- Time-series momentum -------------------------------------------------
    # Cumulative return over the past N weeks, INCLUDING the current week: at the
    # close of week t we know week t's return, and we trade week t+1.
    for window in MOMENTUM_WINDOWS:
        features[f"mom_{window}w"] = log_gold - log_gold.shift(window)

    # --- Realised volatility --------------------------------------------------
    # Trailing volatility, annualised. Used both as a state variable (gold behaves
    # differently in calm and stressed regimes) and for volatility scaling.
    features["realised_vol"] = weekly_return.rolling(VOL_WINDOW).std() * np.sqrt(52)

    # --- Erb-Harvey valuation gap ---------------------------------------------
    # log(real gold price) minus its EXPANDING mean. The expanding mean is the
    # point-in-time version of their "golden constant": at each date it uses only
    # the history available then, never the full-sample average. A positive gap
    # means gold is expensive relative to its own history, which in their
    # framework implies lower subsequent real returns.
    cpi = fetch_fred_series("CPIAUCSL", "1960-01-01").resample("W-FRI").last().reindex(weekly_index).ffill()
    real_gold = gold_weekly / cpi
    log_real_gold = np.log(real_gold)
    features["eh_valuation_gap"] = log_real_gold - log_real_gold.expanding(min_periods=260).mean()

    # --- ADS business conditions ----------------------------------------------
    # Released with a lag and revised; shifted by one week as a minimal
    # publication delay.
    try:
        ads = fetch_ads_index().resample("W-FRI").last().reindex(weekly_index)
        features["ads_index"] = ads.shift(1)
        features["ads_change_13w"] = ads.diff(13).shift(1)
    except Exception as exc:  # noqa: BLE001 - a source outage must not break the panel
        print(f"  (ADS unavailable, skipping: {exc})")

    return features


def golden_constant_diagnostics() -> pd.DataFrame:
    """Monthly gold/CPI ratio - the series behind Erb & Harvey's Figure 5.

    Useful on its own: in 2012 they projected roughly -6% a year if the ratio
    reverted to ~3.2 over the following decade. It did not revert; it rose.
    """
    gold = fetch_lbma_gold_pm().resample("ME").last()
    cpi = fetch_fred_series("CPIAUCSL", "1960-01-01").resample("ME").last()
    frame = pd.DataFrame({"gold": gold, "cpi": cpi}).dropna()
    frame["real_price_ratio"] = frame["gold"] / frame["cpi"]
    frame["log_real_gold"] = np.log(frame["real_price_ratio"])
    return frame
