# ============================================================
# Step 4: Assemble final analysis table → city_dataset.csv
# 全样本均为 brewery>0（Step 2 inner join）。密度分母统一为 adult_pop。
# ============================================================
import pandas as pd
import numpy as np

city = acs_joined.copy()

# ---- 0. 数值化 ----
city["TotalPopulation"] = pd.to_numeric(
    city["TotalPopulation"].astype(str).str.replace(",", "", regex=False), errors="coerce")
city["adult_pop"] = pd.to_numeric(city["adult_pop"], errors="coerce")

# ---- 1. 统一分母 = adult_pop，丢掉缺失/<=0 ----
_bad_denom = city["adult_pop"].isna() | (city["adult_pop"] <= 0)
print(f"Dropping {int(_bad_denom.sum())} cities with missing/zero adult_pop")
city = city[~_bad_denom].copy()

# ---- 2. 按同一个 adult_pop 砍掉最小 5% ----
_p5 = city["adult_pop"].quantile(0.05)
_n = len(city)
city = city[city["adult_pop"] >= _p5].copy()
print(f"Excluded bottom 5% by adult_pop (thr {_p5:.0f}): {_n-len(city):,} removed → {len(city):,}")

# ---- 3. sentinel→NaN，rate clamp，med_age 合理性过滤 ----
_SENTINEL = [-666666666,-999999999,-888888888,-333333333,-222222222,-111111111]
_acs = ["med_hh_income","med_age","acs_total_pop","poverty_rate","unemp_rate",
        "pct_white","pct_black","pct_hispanic","pct_bachelors"]
for _c in _acs:
    if _c in city.columns:
        city[_c] = pd.to_numeric(city[_c], errors="coerce")
        city[_c] = city[_c].where(~city[_c].isin(_SENTINEL), np.nan)
for _c in ["poverty_rate","unemp_rate","pct_white","pct_black","pct_hispanic","pct_bachelors"]:
    city[_c] = city[_c].clip(0, 100)

# med_age 落在人类合理区间外 = 脏数据（group-quarters 之类，你那个 2.9 岁就是）
_bad_age = ~city["med_age"].between(15, 90)
print(f"med_age set NaN for {int(_bad_age.sum())} implausible rows")
city.loc[_bad_age, "med_age"] = np.nan

# ---- 4. per-10k 密度：唯一分母 adult_pop ----
_denom = city["adult_pop"].astype(float)
city["brewery_per_10k"] = city["brewery_count"] / _denom * 10_000
city["prod_per_10k"]    = city["n_production"]  / _denom * 10_000
city["cons_per_10k"]    = city["n_consumption"] / _denom * 10_000

city["any_brewery"] = (city["brewery_count"] > 0).astype(int)

# ---- 5. asinh（在截尾前算好，两份数据都带上）----
city["asinh_brew_per_10k"] = np.arcsinh(city["brewery_per_10k"])
city["asinh_prod_per_10k"] = np.arcsinh(city["prod_per_10k"])
city["asinh_cons_per_10k"] = np.arcsinh(city["cons_per_10k"])

# 截尾前留一份，给稳健性块做 tail-sensitivity
city_dataset_untrimmed = city.drop(columns=["city_norm","state_norm","pop_denom"],
                                    errors="ignore").copy()

# ---- 6. 砍掉 brewery_per_10k 最高 5% ----
_p95 = city["brewery_per_10k"].quantile(0.95)
_n = len(city)
city = city[city["brewery_per_10k"] <= _p95].copy()
print(f"Excluded top 5% brewery_per_10k (thr {_p95:.2f}/10k): {_n-len(city):,} removed → {len(city):,}")

# ---- 7. 收尾 ----
city = city.drop(columns=["city_norm","state_norm","pop_denom"], errors="ignore")
city.to_csv("city_dataset.csv", index=False)
print("Saved city_dataset.csv")

_key = ["fmd","binge","brewery_per_10k","prod_per_10k","cons_per_10k","med_hh_income",
        "med_age","poverty_rate","unemp_rate","pct_bachelors","pct_white","pct_black","pct_hispanic"]
print(f"\nFinal shape: {city.shape}  (every row has >=1 brewery)")
_m = city[_key].isna().sum()
print("Missing:\n", _m[_m>0].to_string() if (_m>0).any() else "  none")
print(city[_key].describe().round(2).to_string())

city_dataset = city