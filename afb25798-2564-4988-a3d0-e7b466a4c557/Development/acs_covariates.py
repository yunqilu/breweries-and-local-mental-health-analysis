
# ============================================================
# Step 3: Pull ACS 5-year covariates for all US places
#         via Census API, join to PLACES base on GEOID
# ============================================================
import os
import requests
import pandas as pd
import numpy as np

API_KEY = os.environ.get("CENSUS_API_KEY", "8105c275281dd38eda96407d44eea6effdcf9081")

# ACS 5-year 2023 (most recent complete release)
BASE_URL = "https://api.census.gov/data/2023/acs/acs5"

ACS_VARS = (
    "B19013_001E,"  # median HH income
    "B01002_001E,"  # median age
    "B01003_001E,"  # total pop
    "B17001_002E,"  # poverty count
    "B17001_001E,"  # poverty universe
    "B23025_005E,"  # unemployed
    "B23025_003E,"  # labor force
    "B03002_001E,"  # race universe
    "B03002_003E,"  # nh white
    "B03002_004E,"  # nh black
    "B03002_012E,"  # hispanic
    "B15003_001E,"  # edu universe
    "B15003_022E,"  # bachelor's
    "B15003_023E,"  # master's
    "B15003_024E,"  # professional
    "B15003_025E"   # doctorate
)

# ---- Pull state by state ----
_state_fips = (
    brewery_city["LocationID"]
    .str[:2]
    .unique()
    .tolist()
)
_state_fips = [s for s in _state_fips if len(s) == 2 and s.isdigit()]
_state_fips.sort()
print(f"Pulling ACS for {len(_state_fips)} states...")

_frames = []
for _sf in _state_fips:
    _url = (
        f"{BASE_URL}?get={ACS_VARS}"
        f"&for=place:*&in=state:{_sf}"
        f"&key={API_KEY}"
    )
    _r = requests.get(_url, timeout=30)
    if _r.status_code != 200:
        print(f"  WARNING: state {_sf} returned {_r.status_code} — skipping")
        continue
    _data = _r.json()
    _df   = pd.DataFrame(_data[1:], columns=_data[0])
    _frames.append(_df)

acs_raw = pd.concat(_frames, ignore_index=True)
print(f"ACS raw rows: {len(acs_raw):,}")

# ---- Build GEOID and coerce numerics ----
acs_raw["LocationID"] = (
    acs_raw["state"].str.zfill(2) + acs_raw["place"].str.zfill(5)
)

_num_cols = [c for c in acs_raw.columns if c not in ("state", "place", "LocationID")]
for _c in _num_cols:
    acs_raw[_c] = pd.to_numeric(acs_raw[_c], errors="coerce")

# ---- Replace ALL Census sentinel values with NaN ----
# Sentinel values are negative large integers the Census uses for suppressed/N/A cells.
# Must do this BEFORE any filtering or rate computation.
_SENTINEL = [-666666666, -999999999, -888888888, -333333333, -222222222, -111111111]
_n_sentinels = 0
for _c in _num_cols:
    _mask = acs_raw[_c].isin(_SENTINEL)
    _n_sentinels += _mask.sum()
    acs_raw[_c] = acs_raw[_c].where(~_mask, other=np.nan)
print(f"Replaced {_n_sentinels:,} sentinel values with NaN")

# ---- Drop rows where income OR age is negative after sentinel removal ----
# These are non-sentinel bad values (e.g. encoding errors).
_n_before = len(acs_raw)
_bad_income = acs_raw["B19013_001E"].notna() & (acs_raw["B19013_001E"] < 0)
_bad_age    = acs_raw["B01002_001E"].notna()  & (acs_raw["B01002_001E"] < 0)
_drop_mask  = _bad_income | _bad_age
acs_raw = acs_raw[~_drop_mask].reset_index(drop=True)
print(f"Dropped {_n_before - len(acs_raw):,} rows with negative income or age "
      f"after sentinel removal → {len(acs_raw):,} rows remain")

# ---- Sanity check: confirm no negative income/age remain ----
assert (acs_raw["B19013_001E"].dropna() >= 0).all(), "Negative income still present!"
assert (acs_raw["B01002_001E"].dropna() >= 0).all(), "Negative age still present!"
print("✓ No negative income or age values remain")

# ---- Derived rates ----
acs_raw["poverty_rate"]  = acs_raw["B17001_002E"] / acs_raw["B17001_001E"] * 100
acs_raw["unemp_rate"]    = acs_raw["B23025_005E"] / acs_raw["B23025_003E"] * 100
acs_raw["pct_white"]     = acs_raw["B03002_003E"] / acs_raw["B03002_001E"] * 100
acs_raw["pct_black"]     = acs_raw["B03002_004E"] / acs_raw["B03002_001E"] * 100
acs_raw["pct_hispanic"]  = acs_raw["B03002_012E"] / acs_raw["B03002_001E"] * 100
_bach_cols = ["B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E"]
acs_raw["pct_bachelors"] = acs_raw[_bach_cols].sum(axis=1) / acs_raw["B15003_001E"] * 100

acs_covs = acs_raw[[
    "LocationID",
    "B19013_001E",
    "B01002_001E",
    "B01003_001E",
    "poverty_rate",
    "unemp_rate",
    "pct_white",
    "pct_black",
    "pct_hispanic",
    "pct_bachelors",
]].rename(columns={
    "B19013_001E": "med_hh_income",
    "B01002_001E": "med_age",
    "B01003_001E": "acs_total_pop",
})

print(f"acs_covs shape: {acs_covs.shape}")

# ---- Join to brewery_city on exact GEOID ----
acs_joined = brewery_city.merge(acs_covs, on="LocationID", how="left")

# ---- Audit ----
_matched = acs_joined["med_hh_income"].notna().sum()
print(f"\n=== ACS join audit ===")
print(f"PLACES cities          : {len(acs_joined):,}")
print(f"Matched to ACS         : {_matched:,}  ({_matched/len(acs_joined)*100:.1f}%)")
print(f"Unmatched              : {acs_joined['med_hh_income'].isna().sum():,}")
print("\nACS covariate summary (cleaned):")
print(acs_joined[["med_hh_income","med_age","poverty_rate","unemp_rate",
                   "pct_bachelors","pct_white","pct_black","pct_hispanic"]].describe().round(1))
