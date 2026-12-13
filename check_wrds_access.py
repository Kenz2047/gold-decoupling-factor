# %% [markdown]
# # Check WRDS access
#
# Run this ONCE to discover exactly which WRDS libraries Imperial subscribes to.
# It prints every library you can actually query, then highlights the ones that
# could carry gold / commodity prices (Datastream, Refinitiv/Thomson, Bloomberg,
# CRSP, Compustat).
#
# First run will prompt for your WRDS username and password, then offer to
# create a ~/.pgpass file so you are not asked again.
#
#   pip install wrds
#   python3 check_wrds_access.py

# %%
import wrds

# %%
# Connecting prompts for credentials on first use.
db = wrds.Connection()

# %%
# --- 1. Everything Imperial actually subscribes to -----------------------------

libraries = sorted(db.list_libraries())
print(f"\nYou have access to {len(libraries)} WRDS libraries.\n")
print(", ".join(libraries))

# %%
# --- 2. Filter to the vendors most likely to hold gold / commodity prices ------

KEYWORDS = ["tr_", "trds", "datastream", "ds_", "refinitiv", "thomson",
            "bloomberg", "crsp", "comp", "futures", "commodit", "cme", "ravenpack"]

candidates = [lib for lib in libraries if any(k in lib.lower() for k in KEYWORDS)]

print(f"\n--- Candidate libraries for gold / commodity / news data ({len(candidates)}) ---")
for lib in candidates:
    print(f"  {lib}")

# %%
# --- 3. Inspect the tables inside each candidate library -----------------------
# Datastream commodity data usually sits in a library whose name contains
# 'tr_ds' or 'datastream'. The classic Datastream mnemonic for LBMA gold is
# GOLDBLN ("Gold Bullion LBM $/Troy Ounce").

for lib in candidates:
    try:
        tables = db.list_tables(library=lib)
        print(f"\n=== {lib} ({len(tables)} tables) ===")
        print("  " + ", ".join(sorted(tables)[:40]))
        if len(tables) > 40:
            print(f"  ... and {len(tables) - 40} more")
    except Exception as exc:
        print(f"\n=== {lib} === could not list tables: {exc}")

# %%
db.close()
print("\nDone. Copy the output above and share it so the right gold series can be wired in.")
