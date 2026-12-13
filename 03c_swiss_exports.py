# %% [markdown]
# # 03c - Swiss precious-metal exports by destination
#
# Builds `data/raw/swiss_pm_exports.csv`, the input for the `swiss_east_share`
# signal in 03. Run once; the result is cached, so 03 does not repeat the ~600MB
# download.
#
# ## Why this series matters
#
# Switzerland refines roughly 70% of the world's gold, so its export
# destinations are the clearest available measurement of where physical metal
# actually goes. It is the "West sells, East buys" leg of the thesis, recorded by
# a customs authority rather than inferred from prices.
#
# ## Source
#
# Swiss Federal Office for Customs and Border Security (FOCBS), foreign-trade
# statistics by nature of goods and country, published on opendata.swiss:
#   * definitive archive, 1988-2024 (~600MB zip of nested zips)
#   * provisional file for the current and previous year
#
# Category **WA2 = 13.2**, "Precious metals (including gold and silver bars from
# 1.1.2012)". The series starts in 2012 because gold and silver bars only entered
# Swiss trade statistics on 1 January 2012.
#
# ## Two caveats that belong in the report
#
# 1. **The category mixes metals.** 13.2 covers gold, silver and platinum and
#    cannot separate them. By VALUE gold dominates - India, China and Hong Kong
#    are the top three destinations - while by WEIGHT silver dominates, being far
#    heavier per franc. The share is therefore computed on value.
# 2. **The eastward pivot is not new.** The East share peaked at 79% in 2013,
#    during the gold crash when Western ETFs were liquidating, then fell to 50%
#    by 2019 before recovering to 58-70%. It is cyclical and predates 2022, which
#    qualifies the common "the East started buying after 2022" narrative.

# %%
from __future__ import annotations

import glob
import zipfile
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = RAW_DIR / "_swiss_work"
WORK_DIR.mkdir(exist_ok=True)

# Resolved from the opendata.swiss package "Goods: Foreign trade by nature of
# goods / country". These are Nextcloud share links; they stream a generated zip
# and send no content-length, so a truncated download is possible - the script
# validates the archive before using it.
DEFINITIVE_URL = "https://share.dma.swiss/public.php/dav/files/GjDCdYJjZyE9cXi?accept=zip"
PROVISIONAL_URL = "https://share.dma.swiss/public.php/dav/files/rJdDMm62siTDjgn?accept=zip"

GOLD_CATEGORY = "13.2"   # WA2: precious metals incl. gold/silver bars
START_YEAR = 2012

# %%
# --- Download and validate -------------------------------------------------------


def download(url: str, dest: Path) -> Path:
    """Download and verify it really is a readable zip (a truncated stream is not)."""
    if dest.exists():
        try:
            zipfile.ZipFile(dest).namelist()
            print(f"  cached and valid: {dest.name}")
            return dest
        except zipfile.BadZipFile:
            print(f"  cached file corrupt, re-downloading: {dest.name}")
            dest.unlink()

    print(f"  downloading {dest.name} ...")
    with requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, stream=True, timeout=1800) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)

    zipfile.ZipFile(dest).namelist()  # raises BadZipFile if truncated
    print(f"  downloaded {dest.stat().st_size / 1e6:.0f} MB")
    return dest


def extract_inner_csv(archive: Path, wanted: str, out_dir: Path) -> list[Path]:
    """These archives nest zips inside zips; pull out the CSV for `wanted`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outer = zipfile.ZipFile(archive)
    inner_names = [n for n in outer.namelist() if wanted in n and n.endswith(".zip")]
    paths = []
    for name in inner_names:
        outer.extract(name, out_dir)
        inner = zipfile.ZipFile(out_dir / name)
        inner.extractall(out_dir)
        paths += [Path(p) for p in glob.glob(str(out_dir / "*.csv"))]
    return sorted(set(paths))


# %%
# --- Definitive history (1988-2024) ----------------------------------------------
# 714MB CSV, semicolon-separated, latin-1 encoded, so it is streamed in chunks and
# filtered down to the precious-metals category before anything is held in memory.

print("Definitive archive:")
def_zip = download(DEFINITIVE_URL, WORK_DIR / "swiss_trade_definitive.zip")
def_csvs = extract_inner_csv(def_zip, "WA_EXP_def_en", WORK_DIR / "def")

DEF_COLS = ["Year", "Month", "WA2", "Country_isoAlpha2", "Quantity_kg", "Value_CHF"]
parts = []
for csv_path in def_csvs:
    for chunk in pd.read_csv(csv_path, sep=";", usecols=DEF_COLS, chunksize=1_000_000,
                             low_memory=False, encoding="latin-1"):
        gold = chunk[chunk["WA2"].astype(str) == GOLD_CATEGORY]
        if len(gold):
            gold = gold.copy()
            for col in ("Quantity_kg", "Value_CHF"):
                gold[col] = pd.to_numeric(gold[col], errors="coerce")
            parts.append(gold.groupby(["Year", "Month", "Country_isoAlpha2"], as_index=False)
                         [["Quantity_kg", "Value_CHF"]].sum())

# %%
# --- Provisional file (current years) --------------------------------------------
# Different convention: comma-separated, lower-case column names.

print("Provisional archive:")
prov_zip = download(PROVISIONAL_URL, WORK_DIR / "swiss_trade_provisional.zip")
prov_csvs = extract_inner_csv(prov_zip, "WA_EXP_PROV", WORK_DIR / "prov")

PROV_RENAME = {
    "year": "Year", "month": "Month",
    "countryofdestinationisoalpha2": "Country_isoAlpha2",
    "netmass": "Quantity_kg", "value_chf": "Value_CHF",
}
for csv_path in prov_csvs:
    frame = pd.read_csv(csv_path, low_memory=False)
    frame = frame[frame["wa2"].astype(str) == GOLD_CATEGORY].rename(columns=PROV_RENAME)
    if len(frame):
        for col in ("Quantity_kg", "Value_CHF"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        parts.append(frame.groupby(["Year", "Month", "Country_isoAlpha2"], as_index=False)
                     [["Quantity_kg", "Value_CHF"]].sum())

# %%
# --- Combine and save --------------------------------------------------------------

exports = (pd.concat(parts, ignore_index=True)
           .groupby(["Year", "Month", "Country_isoAlpha2"], as_index=False)
           [["Quantity_kg", "Value_CHF"]].sum())
exports = exports[exports["Year"] >= START_YEAR]

out_path = RAW_DIR / "swiss_pm_exports.csv"
exports.to_csv(out_path, index=False)

print(f"\nSaved {len(exports)} rows to {out_path}")
print(f"Coverage: {exports['Year'].min()} -> {exports['Year'].max()}, "
      f"{exports['Country_isoAlpha2'].nunique()} destinations")

# %%
# --- Sanity check: is the eastward flow visible? -----------------------------------

east = ["CN", "HK", "IN"]
by_year = exports.groupby("Year")["Value_CHF"].sum()
east_by_year = exports[exports["Country_isoAlpha2"].isin(east)].groupby("Year")["Value_CHF"].sum()

print("\nShare of Swiss precious-metal exports going to China, Hong Kong and India:")
for year in sorted(by_year.index):
    if year in east_by_year:
        print(f"  {year}: {east_by_year[year] / by_year[year] * 100:5.1f}%")
print("\nNext: re-run 03_gdf_signals.py to fold this into the weekly signal panel.")
