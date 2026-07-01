# ============================================================
# Step 1: Build PLACES base table (one row per place) — FIXED
# ============================================================
import pandas as pd
PLACES_PATH = "PLACES__Local_Data_for_Better_Health,_Place_Data,_2025_release_20260629.csv"
_COLS = ["StateAbbr", "StateDesc", "LocationName", "LocationID", "MeasureId", "DataValueTypeID", "Data_Value", "TotalPopulation", "TotalPop18plus"]
_raw = pd.read_csv(PLACES_PATH, usecols=_COLS, dtype={"LocationID": str})
print(f"raw rows loaded  : {len(_raw):,}")
print(f"unique places    : {_raw['LocationID'].nunique():,}")

# --- AUDIT: are PA's big cities even in the raw file? ---
_pa = _raw[_raw["StateAbbr"] == "PA"]
_pahit = _pa[_pa["LocationName"].str.contains("Pittsburgh|Philadelphia", case=False, na=False)]
print(f"\nRAW PA Pittsburgh/Philadelphia rows: {len(_pahit)}")
print(_pahit[["LocationName","LocationID","TotalPop18plus"]].drop_duplicates().to_string())

# --- Filter to the two measures, CrdPrv only ---
_mask = _raw["MeasureId"].isin(["MHLTH", "BINGE"]) & (_raw["DataValueTypeID"] == "CrdPrv")
_filtered = _raw[_mask].copy()
_filtered["Data_Value"] = pd.to_numeric(_filtered["Data_Value"], errors="coerce")
print(f"\nafter measure+type filter: {len(_filtered):,} rows")

# --- Pivot measures on LocationID ONLY (no population in index -> no NaN-row drops) ---
_measures = _filtered.pivot_table(index="LocationID", columns="MeasureId", values="Data_Value", aggfunc="first").reset_index()
_measures.columns.name = None
_measures = _measures.rename(columns={"MHLTH": "fmd", "BINGE": "binge"})

# --- Place attributes (name/state/pop), one row per place, from the full raw set ---
_attr_cols = ["StateAbbr", "StateDesc", "LocationName", "TotalPopulation", "TotalPop18plus"]
_attrs = _raw.groupby("LocationID")[_attr_cols].first().reset_index()
# --- Merge: keep every place, attach measures ---
places_base = _attrs.merge(_measures, on="LocationID", how="left")
places_base["adult_pop"] = pd.to_numeric(
    places_base["TotalPop18plus"].astype(str).str.replace(",", "", regex=False),
    errors="coerce")
places_base["LocationID"] = places_base["LocationID"].str.zfill(7)

# --- Audit ---
print(f"\nplaces_base shape : {places_base.shape}")
print(f"states covered    : {places_base['StateAbbr'].nunique()}")
print(f"missing fmd       : {places_base['fmd'].isna().sum()}")
print(f"missing binge     : {places_base['binge'].isna().sum()}")
print(f"missing adult_pop : {places_base['adult_pop'].isna().sum()}")
_chk = places_base[places_base["LocationName"].str.contains("Pittsburgh|Philadelphia", case=False, na=False)]
print(f"\nPittsburgh/Philadelphia now in places_base: {len(_chk)}")
print(_chk[["StateAbbr","LocationName","fmd","binge","adult_pop"]].to_string())
print(_raw.groupby("LocationID")["TotalPop18plus"].first().notna().mean())