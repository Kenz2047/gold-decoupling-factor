# =============================================================================
#  RAVENPACK GOLD SENTIMENT - paste this whole file into ONE cell and run it.
#  Runs on WRDS Cloud JupyterLab only (not on a laptop: port 9737 is blocked).
#
#  It connects, extracts weekly gold news sentiment for 2004-2026, and writes
#  two CSVs. No decisions to make, nothing to edit.
#
#  Expect roughly 5-15 minutes. Progress prints year by year.
# =============================================================================

import pandas as pd
import wrds

LIBRARY = "rpna"
TABLE_PREFIX = "rpa_full_global_macro"     # Full Edition: all sources
GOLD_ID = "9768FE"                          # "Gold", entity type CMDT
YEARS = range(2004, 2027)

# Filters. These matter more than any modelling choice made later:
#   RELEVANCE >= 75  - below roughly this, the entity is mentioned in passing
#                      rather than being what the story is about.
#   novelty          - drop stories rehashing an event already reported within a
#                      day, so one event carried by 50 outlets counts once rather
#                      than 50 times. Without it "news volume" measures
#                      syndication, not news.
MIN_RELEVANCE = 75

print("Connecting to WRDS...")
db = wrds.Connection()
print("Connected.\n")

# --- Extraction -------------------------------------------------------------
# Aggregated server-side, one year at a time. Filtering on rp_entity_id uses an
# index, so this stays fast despite each yearly table holding ~650M rows.

frames = []
for year in YEARS:
    table = f"{LIBRARY}.{TABLE_PREFIX}_{year}"
    try:
        chunk = db.raw_sql(f"""
            SELECT
                DATE_TRUNC('week', rpa_date_utc::date)  AS week,
                COUNT(*)                                AS n_stories,
                AVG(event_sentiment_score)              AS avg_ess,
                AVG(css)                                AS avg_css,
                AVG(relevance)                          AS avg_relevance,
                SUM(CASE WHEN event_sentiment_score > 0 THEN 1 ELSE 0 END) AS n_positive,
                SUM(CASE WHEN event_sentiment_score < 0 THEN 1 ELSE 0 END) AS n_negative
            FROM {table}
            WHERE rp_entity_id = '{GOLD_ID}'
              AND relevance >= {MIN_RELEVANCE}
              AND (event_similarity_days IS NULL OR event_similarity_days > 1)
            GROUP BY 1
            ORDER BY 1
        """)
        if len(chunk):
            frames.append(chunk)
            print(f"  {year}: {len(chunk):3d} weeks, {int(chunk['n_stories'].sum()):7,d} stories")
        else:
            print(f"  {year}: no rows")
    except Exception as exc:
        print(f"  {year}: SKIPPED - {str(exc)[:80]}")

if not frames:
    raise SystemExit("No data returned. Check the entity id and table names.")

weekly = pd.concat(frames, ignore_index=True).sort_values("week").reset_index(drop=True)

# Net sentiment: bounded, and comparable through time no matter how much the
# volume of indexed news grows. Raw counts trend upward for reasons that have
# nothing to do with gold, so they must never be used directly.
weekly["net_sentiment"] = (
    (weekly["n_positive"] - weekly["n_negative"]) / weekly["n_stories"].replace(0, pd.NA)
)

weekly.to_csv("ravenpack_gold_sentiment.csv", index=False)

print(f"\nWeekly rows: {len(weekly)}")
print(f"Coverage   : {weekly['week'].min()} -> {weekly['week'].max()}")
print(f"Stories    : {int(weekly['n_stories'].sum()):,}")
print("\nFirst rows:")
print(weekly.head(3).to_string(index=False))
print("\nLast rows:")
print(weekly.tail(3).to_string(index=False))

# --- Event mix --------------------------------------------------------------
# What the sentiment score is actually made of. Keeps the signal from being a
# black box in the report. Restricted to one year so it stays cheap.

print("\nEvent breakdown (2024)...")
try:
    events = db.raw_sql(f"""
        SELECT topic, "group", type,
               COUNT(*) AS n,
               AVG(event_sentiment_score) AS avg_ess
        FROM {LIBRARY}.{TABLE_PREFIX}_2024
        WHERE rp_entity_id = '{GOLD_ID}'
          AND relevance >= {MIN_RELEVANCE}
        GROUP BY topic, "group", type
        ORDER BY n DESC
        LIMIT 20
    """)
    events.to_csv("ravenpack_gold_events.csv", index=False)
    print(events.to_string(index=False))
except Exception as exc:
    print(f"  skipped: {str(exc)[:120]}")

db.close()
print("\nDONE. Download these two files and put them in data/raw/ :")
print("   ravenpack_gold_sentiment.csv")
print("   ravenpack_gold_events.csv")
