# ============================================================
# Step 2: Aggregate breweries to city level + join to PLACES
# ============================================================
import pandas as pd
import re

_brew = pd.read_csv("breweries_us_clean.csv", dtype=str)
print(f"breweries loaded: {len(_brew):,}")

# Exclude KY+PA (no PLACES 2025 coverage)
_EXCLUDE = {"kentucky", "pennsylvania"}
_brew["state_norm"] = _brew["state_province"].astype(str).str.strip().str.lower()
print(f"Dropping KY+PA: {_brew['state_norm'].isin(_EXCLUDE).sum()} of {len(_brew)}")
_brew = _brew[~_brew["state_norm"].isin(_EXCLUDE)].copy()

def _norm_city(s):
    s = str(s).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for pat, repl in {r"\bst\b": "saint", r"\bmt\b": "mount", r"\bft\b": "fort"}.items():
        s = re.sub(pat, repl, s)
    s = re.sub(r"\s+(city|town|village|cdp|borough|township)$", "", s)
    return s.strip()

# Normalize brewery cities
_brew["city_norm"] = _brew["city"].apply(_norm_city)

# >>> ALIAS (must run BEFORE aggregation) <
_CONSOLIDATED = {
    ("indiana", "indianapolis"): "Indianapolis city (balance)",
    ("tennessee", "nashville"):  "Nashville-Davidson metropolitan government (balance)",
    ("hawaii", "honolulu"):      "Urban Honolulu",
    ("georgia", "athens"):       "Athens-Clarke County unified government (balance)",
    ("georgia", "macon"):        "Macon-Bibb County",
    ("montana", "butte"):        "Butte-Silver Bow (balance)",
    ("new york", "brooklyn"):      "New York",
    ("new york", "bronx"):         "New York",
    ("new york", "queens"):        "New York",
    ("new york", "staten island"): "New York",
    ("new york", "manhattan"):     "New York",
}
def _alias(r):
    return _norm_city(_CONSOLIDATED.get((r["state_norm"], r["city_norm"]), r["city_norm"]))
_brew["city_norm"] = _brew.apply(_alias, axis=1)
# >>> END ALIAS <

# Aggregate counts
_brew_agg = (_brew.groupby(["state_norm", "city_norm"])
             .agg(brewery_count=("id", "count"),
                  n_production=("type_group", lambda x: (x == "production").sum()),
                  n_consumption=("type_group", lambda x: (x == "consumption").sum()))
             .reset_index())
print(f"unique brewery city-states: {len(_brew_agg):,}")

# Normalize PLACES cities + merge
places_base["city_norm"]  = places_base["LocationName"].apply(_norm_city)
places_base["state_norm"] = places_base["StateDesc"].astype(str).str.strip().str.lower()
brewery_city = places_base.merge(_brew_agg, on=["state_norm", "city_norm"], how="left")
for _c in ["brewery_count", "n_production", "n_consumption"]:
    brewery_city[_c] = brewery_city[_c].fillna(0).astype(int)

# Match audit
_chk = _brew_agg.merge(places_base[["state_norm", "city_norm"]].drop_duplicates(),
                       on=["state_norm", "city_norm"], how="left", indicator=True)
_matched = (_chk["_merge"] == "both").sum()
print(f"Brewery city-states matched : {_matched:,}  ({_matched/len(_brew_agg)*100:.1f}%)")
print(f"PLACES cities with >=1 brewery: {(brewery_city['brewery_count']>0).sum():,}")
_un = _chk[_chk["_merge"] == "left_only"].sort_values("brewery_count", ascending=False)
print("\nTop 15 still-unmatched:")
print(_un[["state_norm", "city_norm", "brewery_count"]].head(15).to_string(index=False))