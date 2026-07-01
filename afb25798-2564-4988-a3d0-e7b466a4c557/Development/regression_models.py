
# ============================================================
# Step 5 — Weighted OLS + HC3 robust SE (numpy fallback)
# statsmodels not available in this environment; we implement
# HC3 sandwich estimator manually.  Weights = adult_pop.
# ============================================================
import numpy as np
import pandas as pd

# ----------------------------------------------------------
# 0.  Prep analysis sample
# ----------------------------------------------------------
ACS_COVARS = [
    "med_hh_income", "pct_bachelors", "med_age",
    "poverty_rate", "unemp_rate",
    "pct_white", "pct_black", "pct_hispanic",
]
Y_COL  = "fmd"
W_COL  = "adult_pop"

REQUIRED = [Y_COL, W_COL, "binge",
            "asinh_brew_per_10k", "asinh_prod_per_10k", "asinh_cons_per_10k",
            "any_brewery"] + ACS_COVARS

_sample = city_dataset.dropna(subset=REQUIRED).copy()
_sample = _sample[_sample[W_COL] > 0].reset_index(drop=True)

# log adult_pop — safe: adult_pop > 0 guaranteed above
_sample["log_adult_pop"] = np.log(_sample[W_COL])

print(f"Analysis sample: {len(_sample):,} cities  "
      f"(dropped {len(city_dataset)-len(_sample):,} for missing data)")

# SDs for standardised effects
# Include log_adult_pop so Std β and partial R² compute correctly for M1_pop
_x_cols_all = [
    "asinh_brew_per_10k", "asinh_prod_per_10k", "asinh_cons_per_10k",
    "binge", "log_adult_pop",
] + ACS_COVARS
_std   = {c: max(_sample[c].std(ddof=1), 1e-12) for c in _x_cols_all}
_std_y = max(_sample[Y_COL].std(ddof=1), 1e-12)

# ----------------------------------------------------------
# 1.  WLS + HC3 core (pure numpy, no scipy)
# ----------------------------------------------------------
def fit_wls(df, y_col, x_cols, w_col):
    d = df[[y_col] + list(x_cols) + [w_col]].dropna().copy()
    y = d[y_col].to_numpy(float)
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in x_cols])
    names = ["const"] + list(x_cols)
    n, k  = X.shape
    w     = d[w_col].to_numpy(float)

    # WLS via sqrt-weight transform
    sw   = np.sqrt(w)
    Xs   = X * sw[:, None]
    ys   = y * sw
    XtX  = Xs.T @ Xs
    XtXi = np.linalg.inv(XtX)
    beta = XtXi @ (Xs.T @ ys)

    # Unweighted residuals
    e_raw = y - X @ beta

    # HC3 leverage: h_ii = x_i' (X'WX)^{-1} x_i * w_i
    XtXi_X = (XtXi @ X.T).T       # (n, k)
    h = np.einsum('ij,ij->i', X, XtXi_X) * w
    h = np.clip(h, 0.0, 0.9999)

    # HC3 sandwich
    u  = sw * e_raw / (1.0 - h)
    Xu = Xs * u[:, None]
    V  = XtXi @ (Xu.T @ Xu) @ XtXi
    se = np.sqrt(np.diag(V))

    df_resid = n - k
    t_stat   = beta / se
    # t-distribution p-values via normal approx for large df
    from math import erfc, sqrt
    def _t_pval(t, df):
        import math
        z = abs(float(t))
        return float(math.erfc(z / math.sqrt(2)))
    p_val = np.array([_t_pval(tv, df_resid) for tv in t_stat])
    tc    = 1.95996  # z_{0.975}
    ci_lo = beta - tc * se
    ci_hi = beta + tc * se

    # Weighted R²
    ybar_w = np.average(y, weights=w)
    ss_res = np.sum(w * e_raw**2)
    ss_tot = np.sum(w * (y - ybar_w)**2)
    r2     = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid

    return dict(
        names=names,
        beta=dict(zip(names, beta)),
        se=dict(zip(names, se)),
        p=dict(zip(names, p_val)),
        t=dict(zip(names, t_stat)),
        ci={nm: (lo, hi) for nm, lo, hi in zip(names, ci_lo, ci_hi)},
        df_resid=df_resid, n=n, r2=r2, adj_r2=adj_r2,
    )

# ----------------------------------------------------------
# 2.  Helpers
# ----------------------------------------------------------
def _std_eff(res, v):
    return res["beta"][v] * _std.get(v, 1.0) / _std_y

def _part_r2(res, v):
    t2 = res["t"][v] ** 2
    return t2 / (t2 + res["df_resid"])

def model_rows(label, res, report_vars):
    rows = []
    for v in report_vars:
        lo, hi = res["ci"][v]
        p_disp = res["p"][v]
        rows.append({
            "Model": label,
            "Variable": v,
            "β": round(res["beta"][v], 4),
            "HC3 SE": round(res["se"][v], 4),
            "p": f"{p_disp:.3g}",
            "95% CI": f"[{lo:.4f}, {hi:.4f}]",
            "Std β": round(_std_eff(res, v), 4),
            "Partial R²": round(_part_r2(res, v), 4),
        })
    return rows

# ----------------------------------------------------------
# 3.  Fit M0–M3, M_type  (UNCHANGED)
# ----------------------------------------------------------
M0 = fit_wls(_sample, Y_COL,
             ["asinh_brew_per_10k"],
             W_COL)

M1 = fit_wls(_sample, Y_COL,
             ["asinh_brew_per_10k"] + ACS_COVARS,
             W_COL)

M2 = fit_wls(_sample, Y_COL,
             ["asinh_brew_per_10k", "binge"] + ACS_COVARS,
             W_COL)

M3 = fit_wls(_sample, Y_COL,
             ["binge"] + ACS_COVARS,
             W_COL)

M_type = fit_wls(_sample, Y_COL,
                 ["asinh_prod_per_10k", "asinh_cons_per_10k"] + ACS_COVARS,
                 W_COL)

# ----------------------------------------------------------
# 4.  NEW: M1_pop — M1 + log(adult_pop) as covariate
#     Tests robustness to spurious ratio correlation and
#     urbanicity confounding.  ASSOCIATIONAL only.
# ----------------------------------------------------------
M1_pop = fit_wls(_sample, Y_COL,
                 ["asinh_brew_per_10k"] + ACS_COVARS + ["log_adult_pop"],
                 W_COL)

# ----------------------------------------------------------
# 5.  Compile and print results table
# ----------------------------------------------------------
_rows  = model_rows("M0  unadjusted",                  M0,     ["asinh_brew_per_10k"])
_rows += model_rows("M1  + ACS covariates",             M1,     ["asinh_brew_per_10k"])
_rows += model_rows("M2  + binge [assoc. only]",        M2,     ["asinh_brew_per_10k", "binge"])
_rows += model_rows("M3  binge baseline",               M3,     ["binge"])
_rows += model_rows("M_type prod vs cons",              M_type, ["asinh_prod_per_10k", "asinh_cons_per_10k"])
_rows += model_rows("M1_pop  + log(adult_pop)",         M1_pop, ["asinh_brew_per_10k", "log_adult_pop"])

reg_table = pd.DataFrame(_rows)

print("\n" + "="*105)
print("REGRESSION RESULTS  (Weighted OLS, weights=adult_pop, HC3 robust SE)")
print("="*105)
print(reg_table.to_string(index=False))

# ----------------------------------------------------------
# 6.  Brewery coefficient comparison: M1 vs M1_pop
# ----------------------------------------------------------
_b1   = M1["beta"]["asinh_brew_per_10k"]
_p1   = M1["p"]["asinh_brew_per_10k"]
_b1p  = M1_pop["beta"]["asinh_brew_per_10k"]
_p1p  = M1_pop["p"]["asinh_brew_per_10k"]
_pct  = (_b1p - _b1) / abs(_b1) * 100

print(f"\nBrewery β: M1={_b1:.4f} (p={_p1:.3g})  →  M1_pop={_b1p:.4f} (p={_p1p:.3g})")
print(f"  % change in brewery β after adding log(adult_pop): {_pct:+.1f}%")
if abs(_pct) <= 10:
    _verdict = "ROBUST — coefficient stable (<10% change)"
elif abs(_pct) <= 30:
    _verdict = "MODERATE SENSITIVITY — coefficient shifts 10–30%"
else:
    _verdict = "SENSITIVE — coefficient changes >30%; ratio confounding or urbanicity may be driving part of M1"
print(f"  Verdict: {_verdict}")

# ----------------------------------------------------------
# 7.  Model R² summary
# ----------------------------------------------------------
print("\nModel R² summary:")
for _lbl, _m in [("M0", M0), ("M1", M1), ("M2", M2), ("M3", M3),
                  ("M_type", M_type), ("M1_pop", M1_pop)]:
    print(f"  {_lbl:10s}  R²={_m['r2']:.4f}  adj-R²={_m['adj_r2']:.4f}  N={_m['n']:,}")

print("\nNOTE: All models are ASSOCIATIONAL. β coefficients are not causal estimates.")
print("      M2 treats binge drinking as a covariate, NOT as a formal mediator.")
print("      M1_pop controls for log(adult_pop) to guard against spurious ratio")
print("      correlation (brewery_per_10k has adult_pop in denominator) and")
print("      urbanicity confounding. Weighting by adult_pop does NOT control for it.")
