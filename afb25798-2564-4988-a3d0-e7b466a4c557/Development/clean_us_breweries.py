# ============================================================
# Open Brewery DB -> clean to US breweries
# ============================================================
import pandas as pd

INPUT_PATH  = "breweries.csv"          # <- set to your uploaded path in Zerve
OUTPUT_PATH = "breweries_us_clean.csv"

DROP_TYPES  = {"closed", "planned"}
PRODUCTION  = {"large", "regional", "contract", "proprietor"}
CONSUMPTION = {"brewpub", "taproom", "micro", "nano", "bar"}

# file isn't valid UTF-8 -> latin-1 reads any byte without error
df = pd.read_csv(INPUT_PATH, dtype=str, encoding="latin-1")
n0 = len(df)

# 1. keep United States only
country = df["country"].astype(str).str.strip().str.lower()
df = df[country == "united states"].copy()
n_us = len(df)

# 2. drop closed / planned
btype = df["brewery_type"].astype(str).str.strip().str.lower()
df = df[~btype.isin(DROP_TYPES)].copy()
n_active = len(df)

# 3. zip5 = first 5 digits of postal_code
df["zip5"] = df["postal_code"].astype(str).str.extract(r"(\d{5})")

# 4. type group: production vs consumption
t = df["brewery_type"].astype(str).str.strip().str.lower()
df["type_group"] = "other"
df.loc[t.isin(PRODUCTION),  "type_group"] = "production"
df.loc[t.isin(CONSUMPTION), "type_group"] = "consumption"

# 5. coords to numeric
df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

# audit
print("== cleaning audit ==")
print(f"raw rows                  : {n0}")
print(f"US rows                   : {n_us}  (dropped {n0 - n_us} non-US)")
print(f"after drop closed/planned : {n_active}  (dropped {n_us - n_active})")
print(f"missing zip5              : {df['zip5'].isna().sum()}")
print(f"missing latitude          : {df['latitude'].isna().sum()}")
print(f"missing longitude         : {df['longitude'].isna().sum()}")
print("\ntype_group counts:\n", df["type_group"].value_counts(dropna=False))

df.to_csv(OUTPUT_PATH, index=False)
print(f"\nsaved {len(df)} rows -> {OUTPUT_PATH}")