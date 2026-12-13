# %% [markdown]
# # 03b - ETF flow signal from CRSP (via WRDS)
#
# Builds the "ETF flow divergence" signal for the GDF from CRSP, which Imperial
# subscribes to on WRDS. Run this once; it writes a CSV that 03_gdf_signals.py
# then picks up automatically.
#
# ## Why CRSP rather than a Goldhub download
#
# The economically meaningful measure of an ETF flow is **creations and
# redemptions of shares**, not the price. When money flows into GLD the sponsor
# creates new shares and buys physical gold; when money leaves, shares are
# redeemed and gold is sold. So the flow is the change in **shares outstanding**
# (CRSP field `SHROUT`), which is exactly what CRSP records daily.
#
# This is a cleaner measure than a "tonnes in trust" screenshot: it is a true
# flow, it is daily, it is survivorship-free, and it comes from an audited
# academic database rather than a marketing page.
#
# The thesis behind the signal: after 2022 Western ETF holdings FELL while the
# gold price ROSE - the "divergence" that traditional models cannot explain.
#
# ## Running this
#
#     pip install wrds
#     python3 03b_wrds_etf_flows.py
#
# It will prompt for your WRDS username and password on first use, then offer to
# save a ~/.pgpass file so you are not asked again.

# %%
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# GLD = SPDR Gold Shares (largest physically-backed gold ETF, launched Nov 2004)
# IAU = iShares Gold Trust (second largest) - included to broaden the measure.
TICKERS = ["GLD", "IAU"]
START_DATE = "2004-01-01"

# %%
# --- Get the data: local CSV if present, otherwise a live WRDS connection -------
#
# WRDS serves its database over PostgreSQL on port 9737. Many home and campus
# networks block that non-standard port outbound, in which case the Python
# client times out even though the credentials are fine and the website works.
# So this script accepts a CSV exported from the WRDS web query form instead.
# See the instructions printed below if the download path is needed.

CSV_PATH = RAW_DIR / "crsp_gld_daily.csv"

WEB_QUERY_INSTRUCTIONS = f"""
Could not reach the WRDS database directly. Either connect to the Imperial VPN
and re-run, or export the data from the WRDS website instead:

  1. Use the QUARTERLY UPDATE (CIZ) query - the Annual Update / Legacy one
     stops at the previous year end:
     https://wrds-www.wharton.upenn.edu/pages/get-data/
     center-research-security-prices-crsp/quarterly-update/
     stock-version-2/daily-stock-file/
  2. Step 1  Date range: {START_DATE} to the latest date offered
  3. Step 2  Company codes: choose 'ticker', enter:  {' '.join(TICKERS)}
  4. Step 3  Tick: PERMNO, Ticker, DlyPrc, DlyVol, ShrOut
  5. Output format: comma-delimited (.csv), then Submit and download
  6. Save the file as: {CSV_PATH}
  7. Re-run this script.
"""


# CRSP now ships two naming conventions and WRDS serves both:
#   * legacy "SIZ"  -> date,       prc,     vol,     shrout
#   * current "CIZ" -> dlycaldt,   dlyprc,  dlyvol,  shrout
# Only the Quarterly Update (CIZ) is kept current, so prefer that one.
COLUMN_ALIASES = {
    "date": ["date", "dlycaldt", "caldt"],
    "prc": ["prc", "dlyprc"],
    "shrout": ["shrout", "dlyshrout", "shrsout"],
    "vol": ["vol", "dlyvol"],
    "ticker": ["ticker", "dlyticker"],
    "permno": ["permno"],
}


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map either CRSP naming convention onto the canonical names used below."""
    df.columns = [str(c).strip().lower() for c in df.columns]

    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        match = next((a for a in aliases if a in df.columns), None)
        if match is not None:
            rename[match] = canonical
    df = df.rename(columns=rename)

    missing = {"date", "prc", "shrout"} - set(df.columns)
    if missing:
        raise SystemExit(
            f"{CSV_PATH} is missing required column(s): {sorted(missing)}.\n"
            f"Columns found: {list(df.columns)}\n"
            "Make sure you ticked ShrOut (shares outstanding) and DlyPrc/Prc in Step 3."
        )

    df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
    return df.dropna(subset=["date"])


if CSV_PATH.exists():
    print(f"Reading CRSP export from {CSV_PATH}")
    daily = _standardise_columns(pd.read_csv(CSV_PATH))
else:
    try:
        import wrds

        db = wrds.Connection()
        print("Connected to WRDS.")

        ticker_list = ", ".join(f"'{t}'" for t in TICKERS)
        # CRSP identifies securities by PERMNO, a permanent id that survives
        # ticker changes, so look the tickers up rather than hard-coding ids.
        names = db.raw_sql(
            f"""SELECT DISTINCT permno, ticker, comnam, namedt, nameendt
                FROM crsp.stocknames WHERE ticker IN ({ticker_list})
                ORDER BY ticker, namedt"""
        )
        print("\nMatching securities in CRSP:")
        print(names.to_string(index=False))
        if names.empty:
            raise SystemExit("No matching securities in crsp.stocknames - is CRSP in your subscription?")

        permno_list = ", ".join(str(p) for p in sorted(names["permno"].unique().astype(int)))
        daily = db.raw_sql(
            f"""SELECT permno, date, ABS(prc) AS prc, shrout, vol
                FROM crsp.dsf
                WHERE permno IN ({permno_list}) AND date >= '{START_DATE}'
                ORDER BY permno, date""",
            date_cols=["date"],
        )
        db.close()
        daily["ticker"] = daily["permno"].astype(int).map(
            names.drop_duplicates("permno").set_index("permno")["ticker"].to_dict()
        )
        daily.to_csv(CSV_PATH, index=False)
        print(f"Cached raw export to {CSV_PATH}")
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"WRDS connection failed: {exc}\n{WEB_QUERY_INSTRUCTIONS}")

print(f"\nRetrieved {len(daily)} daily rows.")
if daily.empty:
    raise SystemExit("No rows returned - check the export or the CRSP subscription.")

# CRSP conventions that matter here:
#   * SHROUT is in THOUSANDS of shares.
#   * PRC is negative when it is a bid/ask midpoint rather than a traded price.
daily["prc"] = daily["prc"].abs()
daily["shares_outstanding"] = daily["shrout"] * 1_000.0
daily["market_cap_usd"] = daily["shares_outstanding"] * daily["prc"]
daily = daily.rename(columns={"prc": "price"})

group_key = "permno" if "permno" in daily.columns else "ticker"
label = "ticker" if "ticker" in daily.columns else group_key
for key, grp in daily.groupby(label):
    print(f"  {key}: {grp['date'].min().date()} -> {grp['date'].max().date()} ({len(grp)} days)")

# %%
# --- Build the flow signal ------------------------------------------------------
# Flow = change in shares outstanding, valued at that day's price. Positive means
# creations (money in); negative means redemptions (money out). Summing across
# the ETFs gives aggregate Western physically-backed ETF demand.

daily = daily.sort_values([group_key, "date"])
daily["share_change"] = daily.groupby(group_key)["shares_outstanding"].diff()
daily["flow_usd"] = daily["share_change"] * daily["price"]

agg = daily.groupby("date").agg(
    shares_outstanding=("shares_outstanding", "sum"),
    flow_usd=("flow_usd", "sum"),
    aum_usd=("market_cap_usd", "sum"),
).reset_index()

# 13-week cumulative flow: a single day's creation/redemption is very noisy,
# whereas a rolling quarter captures the persistent direction of demand.
agg = agg.sort_values("date")
agg["flow_usd_13w"] = agg["flow_usd"].rolling(65, min_periods=20).sum()

# PRICE-INDEPENDENT flow measure - this is the one used as the GDF signal.
#
# A USD flow is contaminated by the gold price: the same creation of shares is
# worth twice as much after the price doubles. Feeding a price-contaminated
# variable into a model that predicts price returns manufactures a mechanical
# relationship rather than an informative one. Measuring the flow as the
# PERCENTAGE CHANGE IN SHARES OUTSTANDING removes the price entirely.
#
# The difference is not academic. Over the post-2022 period the USD measure
# shows +$18bn of "inflows", while shares outstanding are net FLAT (-0.0%) -
# the dollar figure was simply the price rise in disguise.
agg["shares_flow_13w_pct"] = agg["shares_outstanding"].pct_change(65) * 100.0

out_path = RAW_DIR / "gld_etf_flows.csv"
agg.to_csv(out_path, index=False)

print(f"\nSaved {len(agg)} rows to {out_path}")
print(f"Coverage: {agg['date'].min().date()} -> {agg['date'].max().date()}")
print("\nColumns: date, shares_outstanding, flow_usd, aum_usd, flow_usd_13w, shares_flow_13w_pct")

# %%
# --- Quick look at the divergence thesis ----------------------------------------

agg = agg.set_index("date")
pre = agg.loc[:"2022-02-24", "flow_usd"].sum()
post = agg.loc["2022-02-24":, "flow_usd"].sum()
print(f"\nCumulative net ETF flow  pre-Feb2022: ${pre / 1e9:+.1f}bn")
print(f"Cumulative net ETF flow post-Feb2022: ${post / 1e9:+.1f}bn")
print("\n(The 'divergence' thesis expects post-2022 outflows or flat flows despite a rising"
      " gold price - i.e. the marginal buyer was NOT the Western ETF investor.)")
print("\nNext: re-run 03_gdf_signals.py to fold this into the weekly signal panel.")
