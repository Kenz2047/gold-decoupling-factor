# %% [markdown]
# # 03d - RavenPack news sentiment, to run ON the WRDS Cloud
#
# ## Where to run this
#
# NOT on your laptop. WRDS serves its database over port 9737, which your
# network blocks. Paste this into **WRDS Cloud JupyterLab**, which runs on WRDS's
# own machines so the connection is local:
#
#     https://wrds-jupyter.wharton.upenn.edu/user/<your-username>/lab
#
# RavenPack is also far too large to pull through the web query form, so the
# aggregation happens server-side and only a small CSV comes back.
#
# ## Why RavenPack rather than another free index
#
# GPR is a keyword count over 10 newspapers. RavenPack is institutional news
# analytics over 40,000+ sources with entity resolution, relevance scoring and
# 7,000+ classified event types - the kind of data a systematic fund actually
# pays for, which fits the premise of this project better than another public
# academic index.
#
# ## The key discovery
#
# RavenPack tracks **gold itself** as an entity:
#
#     Gold  ->  RP_ENTITY_ID = 9768FE,  RP_ENTITY_TYPE = CMDT (commodity)
#
# So this is not a proxy. It is news sentiment about gold, directly.
# China is `13FF12` (type PLCE). The rest are resolved by SQL below rather than
# by hand, which is both faster and reproducible.
#
# Field names below were read off the WRDS query form for
# "RPA 1.0 - Full Edition - Global Macro", so they match the live schema.

# %%
# =========================== STEP 1: DISCOVER ================================

import wrds

db = wrds.Connection()

libraries = [lib for lib in db.list_libraries() if "raven" in lib.lower() or "rpna" in lib.lower()]
print("RavenPack libraries:", libraries)

for lib in libraries:
    tables = db.list_tables(library=lib)
    print(f"\n=== {lib} ({len(tables)} tables) ===")
    for table in sorted(tables):
        print("   ", table)

# %% [markdown]
# Look for the **Global Macro Full Edition** table in the output above, then set
# LIBRARY and TABLE below. Names vary between installations, which is why they
# are not hard-coded.

# %%
# =========================== STEP 2: CONFIRM SCHEMA ==========================
# The Global Macro data is PARTITIONED BY YEAR - there is no single table, which
# is why a query against one name fails. Editions available:
#   rpa_full_global_macro_YYYY  - all sources (used here: widest coverage)
#   rpa_djpr_global_macro_YYYY  - Dow Jones and PR newswires only
#   rpa_web_global_macro_YYYY   - web sources only
# All run 2000-2026.

LIBRARY = "rpna"
TABLE_PREFIX = "rpa_full_global_macro"
YEARS = list(range(2004, 2027))
GOLD_ID = "9768FE"          # Gold, entity type CMDT

print(db.describe_table(library=LIBRARY, table=f"{TABLE_PREFIX}_2024"))

# Does gold actually appear, and how often?
probe = db.raw_sql(f"""
    SELECT COUNT(*) AS n_rows,
           MIN(rpa_date_utc) AS first_date,
           MAX(rpa_date_utc) AS last_date
    FROM {LIBRARY}.{TABLE_PREFIX}_2024
    WHERE rp_entity_id = '{GOLD_ID}'
""")
print("\nGold in 2024:")
print(probe.to_string(index=False))

# %%
# =========================== STEP 3: FIND ENTITIES ============================
# Resolve entities in SQL rather than through the web lookup. One recent year is
# enough to see what exists. Types: CMDT commodity, CURR currency, PLCE place.

entities = db.raw_sql(f"""
    SELECT entity_type, entity_name, rp_entity_id, COUNT(*) AS n_stories
    FROM {LIBRARY}.{TABLE_PREFIX}_2024
    WHERE entity_type IN ('CMDT', 'CURR')
    GROUP BY entity_type, entity_name, rp_entity_id
    HAVING COUNT(*) > 1000
    ORDER BY entity_type, n_stories DESC
    LIMIT 40
""")
print("Commodity and currency entities by news volume (2024):")
print(entities.to_string(index=False))

# %%
# =========================== STEP 4: EXTRACT =================================
# Loop year by year and aggregate to weekly server-side, so only a small frame
# is ever held in memory.
#
# Two filters that matter more than any modelling choice:
#   * relevance >= 75 - below roughly 75 the entity is mentioned in passing
#     rather than being what the story is about (RavenPack's own guidance).
#   * event_similarity_days > 1 - drops stories that merely rehash an event
#     already reported within the last day. Without it, one event carried by 50
#     outlets counts 50 times and "news volume" measures syndication rather than
#     news. This is the most commonly forgotten filter in news data.

import pandas as pd

frames = []
for year in YEARS:
    table = f"{LIBRARY}.{TABLE_PREFIX}_{year}"
    try:
        chunk = db.raw_sql(f"""
            SELECT
                DATE_TRUNC('week', rpa_date_utc::date) AS week,
                COUNT(*)                   AS n_stories,
                AVG(event_sentiment_score) AS avg_ess,
                AVG(css)                   AS avg_css,
                SUM(CASE WHEN event_sentiment_score > 0 THEN 1 ELSE 0 END) AS n_positive,
                SUM(CASE WHEN event_sentiment_score < 0 THEN 1 ELSE 0 END) AS n_negative
            FROM {table}
            WHERE rp_entity_id = '{GOLD_ID}'
              AND relevance >= 75
              AND (event_similarity_days IS NULL OR event_similarity_days > 1)
            GROUP BY 1
            ORDER BY 1
        """)
        frames.append(chunk)
        print(f"  {year}: {len(chunk):3d} weeks, {int(chunk['n_stories'].sum()):6d} stories")
    except Exception as exc:
        print(f"  {year}: skipped ({str(exc)[:70]})")

weekly = pd.concat(frames, ignore_index=True).sort_values("week")
print(f"\nTotal weekly rows: {len(weekly)}")
print(weekly.head().to_string(index=False))
print(weekly.tail().to_string(index=False))

weekly.to_csv("ravenpack_gold_sentiment.csv", index=False)
print("\nSaved ravenpack_gold_sentiment.csv")

# %%
# =========================== STEP 5: EVENT BREAKDOWN =========================
# What is the sentiment signal actually made of? Reporting this keeps the signal
# from being a black box.

events = db.raw_sql(f"""
    SELECT topic, "group", type, COUNT(*) AS n,
           AVG(event_sentiment_score) AS avg_ess
    FROM {LIBRARY}.{TABLE_PREFIX}_2024
    WHERE rp_entity_id = '{GOLD_ID}'
      AND relevance >= 75
    GROUP BY topic, "group", type
    ORDER BY n DESC
    LIMIT 25
""")
print(events.to_string(index=False))
events.to_csv("ravenpack_gold_events.csv", index=False)

db.close()

# %% [markdown]
# ## After downloading
#
# Put both CSVs in `data/raw/`. A loader in `03_gdf_signals.py` will build:
#
#   * **net sentiment** = (positive - negative) / total stories. Bounded, and
#     comparable through time regardless of how much news volume grows.
#   * **news volume, standardised** - attention rather than direction.
#
# ## Caveats to record in the report
#
#   * **Coverage grows over time.** RavenPack has added sources over the years,
#     so raw story counts trend upward for reasons unrelated to gold. Always use
#     shares or standardised changes, never raw counts.
#   * **Timestamps are real-time but mappings are not.** Stories are stamped in
#     UTC to the second, but entity mappings are maintained retrospectively, so
#     the point-in-time claim is strong on timing and weaker on entity
#     resolution.
#   * **The relevance and novelty thresholds are choices**, and results are
#     sensitive to both. State them explicitly.
